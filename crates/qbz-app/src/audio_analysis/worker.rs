//! Paced background analysis loop.
//!
//! The host supplies the work ([`JobSource`]) and the gate ([`WorkerGate`]:
//! switched on, and nothing demanding playing). Each job decodes a short
//! excerpt and runs [`qbz_audio_features::analyze`] on a blocking thread;
//! between jobs the worker sleeps, so it never competes with playback.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use qbz_audio_features::decode::decode_excerpt;

use super::store::AudioFeatureStore;
use crate::listen_log::now_unix;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalysisJob {
    /// [`super::item_key`] of the track.
    pub key: String,
    pub path: PathBuf,
}

#[async_trait]
pub trait JobSource: Send + Sync {
    /// Every track that could be analysed. The worker skips settled keys.
    async fn jobs(&self) -> Vec<AnalysisJob>;
}

pub trait WorkerGate: Send + Sync {
    /// The user setting.
    fn enabled(&self) -> bool;
    /// True while background work should wait (for example hi-res playback).
    fn busy(&self) -> bool;
}

#[derive(Debug, Clone, PartialEq)]
pub struct WorkerParams {
    /// Pause after each analysed track.
    pub pace: Duration,
    /// Wait when the gate is closed, before asking again.
    pub gate_wait: Duration,
    /// Wait when nothing is pending, before asking the source again.
    pub idle_wait: Duration,
    /// A failed track is tried again after this many seconds.
    pub retry_failed_after_secs: i64,
    pub excerpt_secs: f32,
}

impl Default for WorkerParams {
    fn default() -> Self {
        Self {
            pace: Duration::from_secs(2),
            gate_wait: Duration::from_secs(30),
            idle_wait: Duration::from_secs(10 * 60),
            retry_failed_after_secs: 30 * 24 * 60 * 60,
            excerpt_secs: qbz_audio_features::decode::DEFAULT_EXCERPT_SECS,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Analysed,
    /// Recorded as a failure; retried after `retry_failed_after_secs`.
    Failed(String),
}

/// Runs until the task is aborted (logout). Never returns on its own.
pub async fn run_worker(
    store: Arc<Mutex<AudioFeatureStore>>,
    source: Arc<dyn JobSource>,
    gate: Arc<dyn WorkerGate>,
    params: WorkerParams,
) {
    loop {
        if !gate_open(gate.as_ref()) {
            tokio::time::sleep(params.gate_wait).await;
            continue;
        }
        let pending = pending_jobs(&store, source.as_ref(), &params).await;
        if pending.is_empty() {
            tokio::time::sleep(params.idle_wait).await;
            continue;
        }
        log::info!("[audio-analysis] {} tracks to analyse", pending.len());
        for job in pending {
            while !gate_open(gate.as_ref()) {
                tokio::time::sleep(params.gate_wait).await;
            }
            if let Outcome::Failed(e) = analyse_job(&store, job.clone(), params.excerpt_secs).await {
                log::debug!("[audio-analysis] {} failed: {e}", job.path.display());
            }
            tokio::time::sleep(params.pace).await;
        }
    }
}

fn gate_open(gate: &dyn WorkerGate) -> bool {
    gate.enabled() && !gate.busy()
}

/// The source's jobs minus settled keys, without duplicates.
pub async fn pending_jobs(
    store: &Arc<Mutex<AudioFeatureStore>>,
    source: &dyn JobSource,
    params: &WorkerParams,
) -> Vec<AnalysisJob> {
    let jobs = source.jobs().await;
    let store = Arc::clone(store);
    let retry = params.retry_failed_after_secs;
    let settled = tokio::task::spawn_blocking(move || {
        store
            .lock()
            .map_err(|_| "audio feature store lock poisoned".to_string())?
            .settled_keys(now_unix(), retry)
    })
    .await
    .map_err(|e| e.to_string())
    .and_then(|r| r);
    let mut seen = match settled {
        Ok(keys) => keys,
        Err(e) => {
            log::warn!("[audio-analysis] cannot read analysis state: {e}");
            return Vec::new();
        }
    };
    jobs.into_iter().filter(|job| seen.insert(job.key.clone())).collect()
}

/// Decode, analyse and store one job, on a blocking thread.
pub async fn analyse_job(
    store: &Arc<Mutex<AudioFeatureStore>>,
    job: AnalysisJob,
    excerpt_secs: f32,
) -> Outcome {
    let store = Arc::clone(store);
    let result = tokio::task::spawn_blocking(move || match analyse_file(&job, excerpt_secs) {
        Ok(features) => store_result(&store, &job.key, Ok(&features)),
        Err(e) => store_result(&store, &job.key, Err(&e)),
    })
    .await;
    result.unwrap_or_else(|e| Outcome::Failed(format!("analysis task failed: {e}")))
}

fn analyse_file(
    job: &AnalysisJob,
    excerpt_secs: f32,
) -> Result<qbz_audio_features::AudioFeatures, String> {
    let excerpt = decode_excerpt(&job.path, excerpt_secs)?;
    qbz_audio_features::analyze(&excerpt.samples, excerpt.sample_rate)
        .ok_or_else(|| "too short to analyse".to_string())
}

fn store_result(
    store: &Mutex<AudioFeatureStore>,
    key: &str,
    result: Result<&qbz_audio_features::AudioFeatures, &String>,
) -> Outcome {
    let Ok(guard) = store.lock() else {
        return Outcome::Failed("audio feature store lock poisoned".into());
    };
    let now = now_unix();
    match result {
        Ok(features) => match guard.put(key, features, now) {
            Ok(()) => Outcome::Analysed,
            Err(e) => Outcome::Failed(e),
        },
        Err(e) => {
            if let Err(write) = guard.mark_failed(key, e, now) {
                log::warn!("[audio-analysis] cannot record failure: {write}");
            }
            Outcome::Failed(e.clone())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;

    fn write_wav(path: &std::path::Path, seconds: u32) {
        let rate: u32 = 22_050;
        let frames = rate * seconds;
        let data_len = frames * 2;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&(rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        for n in 0..frames {
            let phase = 2.0 * std::f64::consts::PI * 440.0 * f64::from(n) / f64::from(rate);
            let sample = (phase.sin() * 0.3 * f64::from(i16::MAX)) as i16;
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        std::fs::File::create(path).unwrap().write_all(&bytes).unwrap();
    }

    struct Fixed(Vec<AnalysisJob>);

    #[async_trait]
    impl JobSource for Fixed {
        async fn jobs(&self) -> Vec<AnalysisJob> {
            self.0.clone()
        }
    }

    struct Gate {
        enabled: AtomicBool,
        busy: AtomicBool,
    }

    impl WorkerGate for Gate {
        fn enabled(&self) -> bool {
            self.enabled.load(Ordering::SeqCst)
        }

        fn busy(&self) -> bool {
            self.busy.load(Ordering::SeqCst)
        }
    }

    fn fast() -> WorkerParams {
        WorkerParams {
            pace: Duration::from_millis(1),
            gate_wait: Duration::from_millis(5),
            idle_wait: Duration::from_millis(5),
            retry_failed_after_secs: 3_600,
            excerpt_secs: 6.0,
        }
    }

    fn job(dir: &std::path::Path, name: &str, key: &str) -> AnalysisJob {
        AnalysisJob {
            key: key.into(),
            path: dir.join(name),
        }
    }

    fn store() -> Arc<Mutex<AudioFeatureStore>> {
        Arc::new(Mutex::new(AudioFeatureStore::open_in_memory().unwrap()))
    }

    #[tokio::test]
    async fn a_good_file_is_stored_and_a_bad_one_is_marked_failed() {
        let dir = tempfile::tempdir().unwrap();
        write_wav(&dir.path().join("good.wav"), 8);
        let store = store();
        let good = analyse_job(&store, job(dir.path(), "good.wav", "local:good"), 6.0).await;
        let bad = analyse_job(&store, job(dir.path(), "missing.wav", "local:bad"), 6.0).await;
        assert_eq!(good, Outcome::Analysed);
        assert!(matches!(bad, Outcome::Failed(_)));
        let guard = store.lock().unwrap();
        assert!(guard.get("local:good").unwrap().is_some());
        assert!(guard.settled_keys(now_unix(), 3_600).unwrap().contains("local:bad"));
    }

    #[tokio::test]
    async fn too_short_files_fail_instead_of_storing_nothing() {
        let dir = tempfile::tempdir().unwrap();
        write_wav(&dir.path().join("short.wav"), 2);
        let outcome = analyse_job(&store(), job(dir.path(), "short.wav", "local:short"), 6.0).await;
        assert_eq!(outcome, Outcome::Failed("too short to analyse".into()));
    }

    #[tokio::test]
    async fn pending_skips_settled_and_duplicate_keys() {
        let dir = tempfile::tempdir().unwrap();
        let store = store();
        store.lock().unwrap().mark_failed("local:done", "x", now_unix()).unwrap();
        let source = Fixed(vec![
            job(dir.path(), "a", "local:done"),
            job(dir.path(), "b", "isrc:SAME"),
            job(dir.path(), "c", "isrc:SAME"),
        ]);
        let pending = pending_jobs(&store, &source, &fast()).await;
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].key, "isrc:SAME");
    }

    #[tokio::test]
    async fn the_worker_analyses_while_open_and_waits_while_busy() {
        let dir = tempfile::tempdir().unwrap();
        write_wav(&dir.path().join("one.wav"), 6);
        write_wav(&dir.path().join("two.wav"), 6);
        let store = store();
        let gate = Arc::new(Gate {
            enabled: AtomicBool::new(true),
            busy: AtomicBool::new(true),
        });
        let source = Arc::new(Fixed(vec![
            job(dir.path(), "one.wav", "local:1"),
            job(dir.path(), "two.wav", "local:2"),
        ]));
        let task = tokio::spawn(run_worker(Arc::clone(&store), source, gate.clone(), fast()));

        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(store.lock().unwrap().count().unwrap(), 0, "worked while busy");

        gate.busy.store(false, Ordering::SeqCst);
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while store.lock().unwrap().count().unwrap() < 2 {
            assert!(std::time::Instant::now() < deadline, "worker did not finish");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        task.abort();
    }
}
