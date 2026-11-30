//! Shared, cached taste profile for one user.
//!
//! Every rail, mix and radio asks this service instead of reading the listen
//! log itself. The profile is rebuilt only when its inputs change or when it
//! is older than the TTL (decay depends on the current time).

use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::Mutex;

use super::profile::{TasteParams, TasteProfile, TasteSignal};
use crate::listen_log::{store::MAX_EVENTS_PER_READ, ListenLogger};

pub const DEFAULT_TTL: Duration = Duration::from_secs(10 * 60);

/// Favorites and playlist adds, supplied by the host.
pub trait SignalSource: Send + Sync {
    /// Must change whenever `signals()` would return different data.
    fn generation(&self) -> u64;
    fn signals(&self) -> Vec<TasteSignal>;
}

/// A source with no explicit signals (tests, or a host without favorites).
pub struct NoSignals;

impl SignalSource for NoSignals {
    fn generation(&self) -> u64 {
        0
    }

    fn signals(&self) -> Vec<TasteSignal> {
        Vec::new()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CacheKey {
    latest_event_id: Option<i64>,
    event_count: u64,
    signal_generation: u64,
}

struct Cached {
    key: CacheKey,
    built_at: Instant,
    profile: Arc<TasteProfile>,
}

pub struct TasteService {
    logger: Arc<ListenLogger>,
    signals: Arc<dyn SignalSource>,
    params: TasteParams,
    ttl: Duration,
    /// Held during a rebuild, so concurrent callers share one build.
    cache: Mutex<Option<Cached>>,
}

impl TasteService {
    pub fn new(
        logger: Arc<ListenLogger>,
        signals: Arc<dyn SignalSource>,
        params: TasteParams,
        ttl: Duration,
    ) -> Self {
        Self {
            logger,
            signals,
            params,
            ttl,
            cache: Mutex::new(None),
        }
    }

    /// The current profile. `now` is unix seconds.
    /// A listen log read error gives a profile from the signals only.
    pub async fn profile(&self, now: i64) -> Arc<TasteProfile> {
        let mut cache = self.cache.lock().await;
        let key = self.cache_key().await;
        if let Some(cached) = cache.as_ref() {
            let fresh = cached.built_at.elapsed() < self.ttl;
            if fresh && key == Some(cached.key) {
                return Arc::clone(&cached.profile);
            }
        }

        let profile = Arc::new(self.build(now).await);
        match key {
            Some(key) => {
                *cache = Some(Cached {
                    key,
                    built_at: Instant::now(),
                    profile: Arc::clone(&profile),
                });
            }
            None => *cache = None,
        }
        profile
    }

    /// Drop the cached profile, for example after "Clear listening history".
    pub async fn invalidate(&self) {
        *self.cache.lock().await = None;
    }

    /// `None` when the listen log cannot be read. Such a key never matches,
    /// so the next call tries again.
    async fn cache_key(&self) -> Option<CacheKey> {
        let latest_event_id = log_err(self.logger.latest_event_id().await)?;
        let event_count = log_err(self.logger.count().await)?;
        Some(CacheKey {
            latest_event_id,
            event_count,
            signal_generation: self.signals.generation(),
        })
    }

    async fn build(&self, now: i64) -> TasteProfile {
        let since = now.saturating_sub(i64::from(self.params.lookback_days) * 86_400);
        let listens = log_err(self.logger.events_since(since, MAX_EVENTS_PER_READ).await)
            .unwrap_or_default();
        let signals = self.signals.signals();
        let params = self.params.clone();
        let built = tokio::task::spawn_blocking(move || {
            TasteProfile::build(now, &params, &listens, &signals)
        })
        .await;
        match built {
            Ok(profile) => profile,
            Err(e) => {
                log::warn!("[taste] profile build task failed: {e}");
                TasteProfile::default()
            }
        }
    }
}

fn log_err<T>(result: Result<T, String>) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(e) => {
            log::warn!("[taste] listen log read failed: {e}");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::listen_log::{ListenMeta, Origin};
    use crate::taste::profile::SignalKind;

    struct Favorites {
        generation: AtomicU64,
        artist: std::sync::Mutex<String>,
    }

    impl SignalSource for Favorites {
        fn generation(&self) -> u64 {
            self.generation.load(Ordering::SeqCst)
        }

        fn signals(&self) -> Vec<TasteSignal> {
            vec![TasteSignal {
                kind: SignalKind::Favorite,
                artist: self.artist.lock().unwrap().clone(),
                artist_qobuz_id: None,
                track: None,
                at: crate::listen_log::now_unix(),
            }]
        }
    }

    async fn logger(dir: &tempfile::TempDir) -> Arc<ListenLogger> {
        ListenLogger::open(dir.path().to_path_buf(), Origin::Install)
            .await
            .unwrap()
    }

    async fn record_play(logger: &ListenLogger, artist: &str) {
        let meta = ListenMeta {
            source: "qobuz".into(),
            source_item_id: artist.into(),
            title: "Song".into(),
            artist: artist.into(),
            duration_ms: 60_000,
            ..Default::default()
        };
        logger.track_started(meta, false).await;
        for second in 0..=60u64 {
            logger.tick(second * 1_000, true).await;
        }
        logger.ended_naturally().await;
    }

    fn service(logger: Arc<ListenLogger>, signals: Arc<dyn SignalSource>, ttl: Duration) -> TasteService {
        TasteService::new(logger, signals, TasteParams::default(), ttl)
    }

    #[tokio::test]
    async fn unchanged_inputs_reuse_the_cached_profile() {
        let dir = tempfile::tempdir().unwrap();
        let log = logger(&dir).await;
        record_play(&log, "Band").await;
        let svc = service(log, Arc::new(NoSignals), DEFAULT_TTL);
        let now = crate::listen_log::now_unix();
        let first = svc.profile(now).await;
        let second = svc.profile(now).await;
        assert!(Arc::ptr_eq(&first, &second));
        assert!(first.artist("Band").is_some());
    }

    #[tokio::test]
    async fn a_new_listen_rebuilds_the_profile() {
        let dir = tempfile::tempdir().unwrap();
        let log = logger(&dir).await;
        record_play(&log, "Band").await;
        let svc = service(Arc::clone(&log), Arc::new(NoSignals), DEFAULT_TTL);
        let now = crate::listen_log::now_unix();
        let first = svc.profile(now).await;
        record_play(&log, "Other").await;
        let second = svc.profile(now).await;
        assert!(!Arc::ptr_eq(&first, &second));
        assert!(second.artist("Other").is_some());
    }

    #[tokio::test]
    async fn a_new_signal_generation_rebuilds_the_profile() {
        let dir = tempfile::tempdir().unwrap();
        let favorites = Arc::new(Favorites {
            generation: AtomicU64::new(1),
            artist: std::sync::Mutex::new("Old".into()),
        });
        let svc = service(logger(&dir).await, favorites.clone(), DEFAULT_TTL);
        let now = crate::listen_log::now_unix();
        assert!(svc.profile(now).await.artist("Old").is_some());
        *favorites.artist.lock().unwrap() = "New".into();
        favorites.generation.store(2, Ordering::SeqCst);
        assert!(svc.profile(now).await.artist("New").is_some());
    }

    #[tokio::test]
    async fn an_expired_ttl_rebuilds_the_profile() {
        let dir = tempfile::tempdir().unwrap();
        let svc = service(logger(&dir).await, Arc::new(NoSignals), Duration::ZERO);
        let now = crate::listen_log::now_unix();
        let first = svc.profile(now).await;
        let second = svc.profile(now).await;
        assert!(!Arc::ptr_eq(&first, &second));
    }

    #[tokio::test]
    async fn invalidate_forces_a_rebuild() {
        let dir = tempfile::tempdir().unwrap();
        let svc = service(logger(&dir).await, Arc::new(NoSignals), DEFAULT_TTL);
        let now = crate::listen_log::now_unix();
        let first = svc.profile(now).await;
        svc.invalidate().await;
        let second = svc.profile(now).await;
        assert!(!Arc::ptr_eq(&first, &second));
    }
}
