//! Background audio analysis for the logged-in user
//! (`qbz_app::audio_analysis`). Started in `auth_qt::bind_per_user_stores`,
//! stopped on logout and at exit.
//!
//! Work: the user's local library files and the Qobuz tracks already in the
//! L2 playback cache. Paused while the setting is off or while hi-res audio
//! plays. Results stay in `<user>/audio_features.db`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use qbz_app::audio_analysis::{
    item_key, run_worker, AnalysisJob, AudioFeatureStore, JobSource, WorkerGate, WorkerParams,
};

/// Above this output rate, analysis waits so it never competes with
/// demanding playback.
const HI_RES_RATE_HZ: u32 = 96_000;
const LIBRARY_PAGE: u64 = 500;

static TASK: Mutex<Option<tokio::task::AbortHandle>> = Mutex::new(None);
static USER_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);

/// (Re)start the worker for the user whose data lives in `user_dir`.
pub fn start(user_dir: &Path) {
    stop();
    let store = match AudioFeatureStore::open_at(user_dir) {
        Ok(store) => Arc::new(Mutex::new(store)),
        Err(e) => {
            log::warn!("[qbz-qt] audio analysis not started: {e}");
            return;
        }
    };
    if let Ok(mut dir) = USER_DIR.lock() {
        *dir = Some(user_dir.to_path_buf());
    }
    let Some(runtime) = crate::TOKIO.get() else {
        return;
    };
    let task = runtime.spawn(run_worker(
        store,
        Arc::new(UserTracks),
        Arc::new(PlaybackGate),
        WorkerParams::default(),
    ));
    if let Ok(mut slot) = TASK.lock() {
        *slot = Some(task.abort_handle());
    }
}

pub fn stop() {
    if let Some(task) = TASK.lock().ok().and_then(|mut slot| slot.take()) {
        task.abort();
    }
    if let Ok(mut dir) = USER_DIR.lock() {
        *dir = None;
    }
}

/// Analysed tracks of the current user, for the Settings page. 0 when no
/// user is bound.
pub fn analysed_count() -> u64 {
    let Some(dir) = USER_DIR.lock().ok().and_then(|d| d.clone()) else {
        return 0;
    };
    AudioFeatureStore::open_at(&dir)
        .and_then(|store| store.count())
        .unwrap_or(0)
}

/// Reorder a mix for smoother transitions with the current user's
/// features. The input order when no user is bound or the store fails.
pub async fn smooth_tracks(tracks: Vec<qbz_models::Track>) -> Vec<qbz_models::Track> {
    let Some(dir) = USER_DIR.lock().ok().and_then(|d| d.clone()) else {
        return tracks;
    };
    let fallback = tracks.clone();
    tokio::task::spawn_blocking(move || match AudioFeatureStore::open_at(&dir) {
        Ok(store) => qbz_app::audio_analysis::smooth_tracks(tracks, &store),
        Err(e) => {
            log::warn!("[qbz-qt] mix order skipped: {e}");
            tracks
        }
    })
    .await
    .unwrap_or(fallback)
}

struct PlaybackGate;

impl WorkerGate for PlaybackGate {
    fn enabled(&self) -> bool {
        crate::reco_prefs_qt::load().analyse_audio
    }

    fn busy(&self) -> bool {
        crate::APP.get().is_some_and(|app| {
            let state = &app.core().player().state;
            let rate = state
                .output_stream_format()
                .map(|(rate, _)| rate)
                .unwrap_or_else(|| state.get_sample_rate());
            state.is_playing() && rate > HI_RES_RATE_HZ
        })
    }
}

struct UserTracks;

#[async_trait]
impl JobSource for UserTracks {
    async fn jobs(&self) -> Vec<AnalysisJob> {
        let mut jobs = library_jobs().await;
        jobs.extend(cache_jobs().await);
        jobs
    }
}

/// Plain audio files of the local library. CUE virtual tracks share one
/// file, SACD virtual tracks have no file, and symphonia cannot decode DSD:
/// those are left out.
async fn library_jobs() -> Vec<AnalysisJob> {
    let mut jobs = Vec::new();
    let mut offset = 0;
    loop {
        let page = tokio::task::spawn_blocking(move || {
            crate::local_state::with_db(|db| {
                db.search_with_filter_page("", offset, LIBRARY_PAGE, true, false, "added-desc")
            })
        })
        .await
        .ok()
        .flatten()
        .unwrap_or_default();
        let page_len = page.len() as u64;
        let plain = page.into_iter().filter(|track| {
            is_plain_audio_file(track.cue_file_path.as_deref(), &track.file_path, &track.format)
        });
        jobs.extend(plain.map(|track| AnalysisJob {
            key: item_key(track.isrc.as_deref(), "local", &track.id.to_string()),
            path: PathBuf::from(track.file_path),
        }));
        if page_len < LIBRARY_PAGE {
            return jobs;
        }
        offset += LIBRARY_PAGE;
    }
}

fn is_plain_audio_file(
    cue_file_path: Option<&str>,
    file_path: &str,
    format: &qbz_library::AudioFormat,
) -> bool {
    cue_file_path.is_none()
        && !file_path.starts_with("sacd:")
        && *format != qbz_library::AudioFormat::Dsd
}

/// `{qobuz_track_id}.audio` files of the L2 playback cache (process-wide).
async fn cache_jobs() -> Vec<AnalysisJob> {
    let Some(dir) = crate::APP
        .get()
        .and_then(|app| app.core().player().playback_storage_directory())
    else {
        return Vec::new();
    };
    tokio::task::spawn_blocking(move || cache_jobs_in(&dir))
        .await
        .unwrap_or_default()
}

fn cache_jobs_in(dir: &Path) -> Vec<AnalysisJob> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let name = path.file_name()?.to_str()?;
            let track_id = name.strip_suffix(".audio")?.parse::<u64>().ok()?;
            Some(AnalysisJob {
                key: item_key(None, "qobuz", &track_id.to_string()),
                path,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_jobs_take_only_track_audio_files() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["123.audio", "123.quality.json", "456.audio.42.tmp", "notes.audio", "789.audio"] {
            std::fs::write(dir.path().join(name), b"x").unwrap();
        }
        let mut keys: Vec<String> = cache_jobs_in(dir.path()).into_iter().map(|j| j.key).collect();
        keys.sort();
        assert_eq!(keys, vec!["qobuz:123", "qobuz:789"]);
    }

    #[test]
    fn virtual_and_dsd_tracks_are_not_plain_files() {
        use qbz_library::AudioFormat;
        assert!(is_plain_audio_file(None, "/music/a.flac", &AudioFormat::Flac));
        assert!(!is_plain_audio_file(Some("/music/a.cue"), "/music/a.flac", &AudioFormat::Flac));
        assert!(!is_plain_audio_file(None, "sacd:/iso/a.iso#3", &AudioFormat::Dsd));
        assert!(!is_plain_audio_file(None, "/music/a.dsf", &AudioFormat::Dsd));
    }
}
