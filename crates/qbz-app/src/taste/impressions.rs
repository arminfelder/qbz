//! What engine mixes showed, and what the user then did with it.
//!
//! `<user>/reco_impressions.db` keeps one row per track, mix and day with
//! the per-signal scores. [`ImpressionStore::samples`] joins them with the
//! listen log: the first listen within [`LABEL_WINDOW_SECS`] after a track
//! was shown labels it played or skipped. Tracks never listened to stay
//! unlabelled; they say nothing about the ranking.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use qbz_reco_engine::{Context, Daypart, Sample, Signal};
use qbz_text_utils::artist_key::normalize_artist_key;
use rusqlite::{params, Connection};

use crate::listen_log::{is_play, is_skip, ListenRow};

pub const DB_FILE: &str = "reco_impressions.db";
pub const LABEL_WINDOW_SECS: i64 = 7 * 24 * 60 * 60;
/// Impressions older than this are deleted and never used for training.
pub const KEEP_SECS: i64 = 180 * 24 * 60 * 60;
/// Training uses at most this many of the newest labelled impressions.
pub const MAX_SAMPLES: usize = 5_000;
const DAY_SECS: i64 = 24 * 60 * 60;

/// Column per signal. The column names are storage, not the enum: renaming
/// a variant must not lose data.
const SIGNAL_COLUMNS: [(Signal, &str); 6] = [
    (Signal::ArtistGraph, "s_graph"),
    (Signal::CoPlay, "s_coplay"),
    (Signal::Collaborative, "s_collab"),
    (Signal::Tags, "s_tags"),
    (Signal::Audio, "s_audio"),
    (Signal::ServiceSuggest, "s_suggest"),
];

#[derive(Debug, Clone, PartialEq)]
pub struct Impression {
    pub artist: String,
    pub title: String,
    pub signals: BTreeMap<Signal, f32>,
}

/// Normalized artist and title, the same identity co-play uses.
pub fn track_key(artist: &str, title: &str) -> String {
    format!("{}\u{1f}{}", normalize_artist_key(artist), normalize_artist_key(title))
}

pub struct ImpressionStore {
    conn: Connection,
}

impl ImpressionStore {
    pub fn open_at(user_dir: &Path) -> Result<Self, String> {
        std::fs::create_dir_all(user_dir)
            .map_err(|e| format!("Failed to create data directory: {e}"))?;
        let conn = Connection::open(user_dir.join(DB_FILE))
            .map_err(|e| format!("Failed to open impressions: {e}"))?;
        Self::with_connection(conn)
    }

    pub fn open_in_memory() -> Result<Self, String> {
        let conn = Connection::open_in_memory()
            .map_err(|e| format!("Failed to open in-memory impressions: {e}"))?;
        Self::with_connection(conn)
    }

    fn with_connection(conn: Connection) -> Result<Self, String> {
        let columns: String = SIGNAL_COLUMNS
            .iter()
            .map(|(_, column)| format!("{column} REAL NOT NULL DEFAULT 0,"))
            .collect();
        conn.execute_batch(&format!(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=2000;
             CREATE TABLE IF NOT EXISTS reco_impressions (
                 shown_day INTEGER NOT NULL,
                 mix_kind  TEXT    NOT NULL,
                 track_key TEXT    NOT NULL,
                 shown_at  INTEGER NOT NULL,
                 {columns}
                 PRIMARY KEY (shown_day, mix_kind, track_key)
             );
             CREATE INDEX IF NOT EXISTS ix_impr_shown ON reco_impressions(shown_at);"
        ))
        .map_err(|e| format!("Failed to create impressions schema: {e}"))?;
        Ok(Self { conn })
    }

    /// Record a shown mix. A track shown again by the same mix on the same
    /// day keeps its first row. Old rows are pruned.
    pub fn record(&mut self, mix_kind: &str, impressions: &[Impression], now: i64) -> Result<(), String> {
        let write = |e: rusqlite::Error| format!("Failed to record impressions: {e}");
        let tx = self.conn.transaction().map_err(write)?;
        let columns: Vec<&str> = SIGNAL_COLUMNS.iter().map(|(_, c)| *c).collect();
        let sql = format!(
            "INSERT OR IGNORE INTO reco_impressions (shown_day, mix_kind, track_key, shown_at, {})
             VALUES (?1, ?2, ?3, ?4, {})",
            columns.join(", "),
            (5..5 + columns.len()).map(|n| format!("?{n}")).collect::<Vec<_>>().join(", ")
        );
        for impression in impressions {
            let scores: Vec<f64> = SIGNAL_COLUMNS
                .iter()
                .map(|(signal, _)| f64::from(impression.signals.get(signal).copied().unwrap_or(0.0)))
                .collect();
            tx.execute(
                &sql,
                params![
                    now.div_euclid(DAY_SECS),
                    mix_kind,
                    track_key(&impression.artist, &impression.title),
                    now,
                    scores[0],
                    scores[1],
                    scores[2],
                    scores[3],
                    scores[4],
                    scores[5],
                ],
            )
            .map_err(write)?;
        }
        tx.execute(
            "DELETE FROM reco_impressions WHERE shown_at < ?1",
            params![now - KEEP_SECS],
        )
        .map_err(write)?;
        tx.commit().map_err(write)
    }

    /// Delete every impression and compact the file.
    pub fn clear(&self) -> Result<(), String> {
        self.conn
            .execute_batch("DELETE FROM reco_impressions; VACUUM; PRAGMA wal_checkpoint(TRUNCATE);")
            .map_err(|e| format!("Failed to clear impressions: {e}"))
    }

    pub fn count(&self) -> Result<u64, String> {
        self.conn
            .query_row("SELECT COUNT(*) FROM reco_impressions", [], |row| row.get::<_, i64>(0))
            .map(|n| n as u64)
            .map_err(|e| format!("Failed to count impressions: {e}"))
    }

    /// Labelled training samples, newest first, at most [`MAX_SAMPLES`].
    /// Each sample carries the context of the listen that labelled it.
    pub fn samples(
        &self,
        listens: &[ListenRow],
        now: i64,
        context_of: &dyn Fn(i64) -> Option<Context>,
    ) -> Result<Vec<Sample>, String> {
        let outcomes = listen_outcomes(listens);
        let columns: Vec<&str> = SIGNAL_COLUMNS.iter().map(|(_, c)| *c).collect();
        let mut stmt = self
            .conn
            .prepare(&format!(
                "SELECT track_key, shown_at, {} FROM reco_impressions
                 WHERE shown_at >= ?1 ORDER BY shown_at DESC",
                columns.join(", ")
            ))
            .map_err(|e| format!("Failed to read impressions: {e}"))?;
        let rows = stmt
            .query_map(params![now - KEEP_SECS], |row| {
                let mut signals = BTreeMap::new();
                for (index, (signal, _)) in SIGNAL_COLUMNS.iter().enumerate() {
                    let score = row.get::<_, f64>(2 + index)? as f32;
                    if score > 0.0 {
                        signals.insert(*signal, score);
                    }
                }
                Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?, signals))
            })
            .map_err(|e| format!("Failed to read impressions: {e}"))?;
        let samples = rows
            .flatten()
            .filter_map(|(key, shown_at, signals)| {
                let (played, listened_at) = label(outcomes.get(&key)?, shown_at)?;
                Some(Sample {
                    signals,
                    played,
                    context: context_of(listened_at),
                })
            })
            .take(MAX_SAMPLES)
            .collect();
        Ok(samples)
    }
}

/// The fixed-weight ranker, used when nothing has been learned.
pub fn prior_ranker() -> Box<dyn qbz_reco_engine::Ranker> {
    Box::new(qbz_reco_engine::LinearRanker::default())
}

/// The ranker for a new mix: fixed weights blended with what earlier mixes
/// of this user taught. Blocking (SQLite); fixed weights on any error.
pub fn mix_ranker(user_dir: Option<&Path>, listens: &[ListenRow], now: i64) -> Box<dyn qbz_reco_engine::Ranker> {
    let Some(dir) = user_dir else {
        return prior_ranker();
    };
    let samples = match ImpressionStore::open_at(dir)
        .and_then(|store| store.samples(listens, now, &local_context))
    {
        Ok(samples) => samples,
        Err(e) => {
            log::warn!("[taste] ranker uses fixed weights: {e}");
            return prior_ranker();
        }
    };
    let ranker = qbz_reco_engine::BlendedRanker::fit(
        qbz_reco_engine::LinearRanker::default(),
        &samples,
        local_context(now),
    );
    log::info!(
        "[taste] ranker: {} labelled impressions, learned share {:.2}",
        samples.len(),
        ranker.share()
    );
    Box::new(ranker)
}

/// Record a shown mix for `user_dir`. Blocking (SQLite).
pub fn record_for_user(user_dir: &Path, mix_kind: &str, impressions: &[Impression], now: i64) -> Result<(), String> {
    if impressions.is_empty() {
        return Ok(());
    }
    ImpressionStore::open_at(user_dir)?.record(mix_kind, impressions, now)
}

/// "Reset what QBZ learned" for `user_dir`. Blocking (SQLite).
pub fn clear_for_user(user_dir: &Path) -> Result<(), String> {
    ImpressionStore::open_at(user_dir)?.clear()
}

/// Per track key: (started_at, played) for every play or skip, oldest first.
fn listen_outcomes(listens: &[ListenRow]) -> HashMap<String, Vec<(i64, bool)>> {
    let mut outcomes: HashMap<String, Vec<(i64, bool)>> = HashMap::new();
    for row in listens {
        let played = if is_play(row.played_ms, row.duration_ms) {
            true
        } else if is_skip(row.end_reason, row.played_ms, row.duration_ms) {
            false
        } else {
            continue;
        };
        outcomes
            .entry(track_key(&row.artist, &row.title))
            .or_default()
            .push((row.started_at, played));
    }
    for list in outcomes.values_mut() {
        list.sort_by_key(|(started_at, _)| *started_at);
    }
    outcomes
}

/// The first outcome within the label window after `shown_at`:
/// (played, when it was listened to).
fn label(outcomes: &[(i64, bool)], shown_at: i64) -> Option<(bool, i64)> {
    outcomes
        .iter()
        .find(|(started_at, _)| *started_at >= shown_at && *started_at - shown_at <= LABEL_WINDOW_SECS)
        .map(|(started_at, played)| (*played, *started_at))
}

/// Local daypart and weekend flag of a unix time, in the system time zone.
pub fn local_context(unix_secs: i64) -> Option<Context> {
    use chrono::{Datelike, TimeZone, Timelike, Weekday};
    let local = chrono::Local.timestamp_opt(unix_secs, 0).single()?;
    Some(Context {
        daypart: Daypart::from_hour(local.hour()),
        weekend: matches!(local.weekday(), Weekday::Sat | Weekday::Sun),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::listen_log::EndReason;

    const NOW: i64 = 1_000_000_000;

    fn no_context(_: i64) -> Option<Context> {
        None
    }

    fn impression(artist: &str, title: &str, signal: Signal, score: f32) -> Impression {
        Impression {
            artist: artist.into(),
            title: title.into(),
            signals: BTreeMap::from([(signal, score)]),
        }
    }

    fn listen(artist: &str, title: &str, at: i64, played: bool) -> ListenRow {
        ListenRow {
            id: at,
            app_session_id: "s".into(),
            origin_id: "o".into(),
            source: "qobuz".into(),
            source_item_id: "1".into(),
            track_id: None,
            album_id: None,
            artist_id: None,
            isrc: None,
            recording_mbid: None,
            title: title.into(),
            artist: artist.into(),
            album: None,
            album_artist: None,
            artwork_key: None,
            duration_ms: 200_000,
            started_at: at,
            ended_at: None,
            played_ms: if played { 200_000 } else { 5_000 },
            end_position_ms: None,
            end_reason: Some(if played { EndReason::Natural } else { EndReason::Skip }),
            context_kind: String::new(),
            context_id: String::new(),
            bit_depth: None,
            sample_rate: None,
            output_backend: None,
        }
    }

    #[test]
    fn listens_after_showing_label_the_impression() {
        let mut store = ImpressionStore::open_in_memory().unwrap();
        store
            .record(
                "daily",
                &[
                    impression("A", "played", Signal::CoPlay, 0.9),
                    impression("B", "skipped", Signal::ServiceSuggest, 0.4),
                    impression("C", "ignored", Signal::Tags, 0.5),
                ],
                NOW,
            )
            .unwrap();
        let listens = vec![listen("a", "PLAYED", NOW + 60, true), listen("B", "skipped", NOW + 120, false)];
        let mut samples = store.samples(&listens, NOW + 1_000, &no_context).unwrap();
        samples.sort_by_key(|s| s.played);
        assert_eq!(samples.len(), 2);
        assert!(!samples[0].played);
        assert_eq!(samples[0].signals[&Signal::ServiceSuggest], 0.4);
        assert!(samples[1].played);
        assert_eq!(samples[1].signals[&Signal::CoPlay], 0.9);
    }

    #[test]
    fn listens_before_showing_or_after_the_window_do_not_count() {
        let mut store = ImpressionStore::open_in_memory().unwrap();
        store.record("daily", &[impression("A", "t", Signal::CoPlay, 0.9)], NOW).unwrap();
        let before = listen("A", "t", NOW - 10, true);
        let late = listen("A", "t", NOW + LABEL_WINDOW_SECS + 10, true);
        assert!(store.samples(&[before, late], NOW + LABEL_WINDOW_SECS * 2, &no_context).unwrap().is_empty());
    }

    #[test]
    fn the_same_track_is_recorded_once_per_mix_and_day() {
        let mut store = ImpressionStore::open_in_memory().unwrap();
        let shown = [impression("A", "t", Signal::CoPlay, 0.9)];
        store.record("daily", &shown, NOW).unwrap();
        store.record("daily", &shown, NOW + 60).unwrap();
        store.record("weekly", &shown, NOW + 60).unwrap();
        let listens = [listen("A", "t", NOW + 120, true)];
        assert_eq!(store.samples(&listens, NOW + 200, &no_context).unwrap().len(), 2);
    }

    #[test]
    fn samples_carry_the_context_of_the_listen_not_of_the_showing() {
        let mut store = ImpressionStore::open_in_memory().unwrap();
        store.record("daily", &[impression("A", "t", Signal::CoPlay, 0.9)], NOW).unwrap();
        let listens = [listen("A", "t", NOW + 3_600, true)];
        let evening_at_listen = |at: i64| {
            let daypart = if at == NOW + 3_600 { Daypart::Evening } else { Daypart::Morning };
            Some(Context { daypart, weekend: false })
        };
        let samples = store.samples(&listens, NOW + 7_200, &evening_at_listen).unwrap();
        assert_eq!(samples[0].context.map(|c| c.daypart), Some(Daypart::Evening));
    }

    #[test]
    fn local_context_maps_a_time_to_a_daypart() {
        assert!(local_context(NOW).is_some());
    }

    #[test]
    fn clear_removes_every_impression() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = ImpressionStore::open_at(dir.path()).unwrap();
        store.record("daily", &[impression("A", "t", Signal::CoPlay, 0.9)], NOW).unwrap();
        assert_eq!(store.count().unwrap(), 1);
        clear_for_user(dir.path()).unwrap();
        assert_eq!(store.count().unwrap(), 0);
    }

    #[test]
    fn old_impressions_are_pruned() {
        let mut store = ImpressionStore::open_in_memory().unwrap();
        store.record("daily", &[impression("A", "old", Signal::CoPlay, 0.9)], NOW).unwrap();
        store.record("daily", &[], NOW + KEEP_SECS + DAY_SECS).unwrap();
        let listens = [listen("A", "old", NOW + 60, true)];
        assert!(store.samples(&listens, NOW + KEEP_SECS + DAY_SECS, &no_context).unwrap().is_empty());
    }
}
