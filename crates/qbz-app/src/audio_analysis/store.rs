//! Per-user store of audio features: `<user>/audio_features.db`.

use std::collections::HashSet;
use std::path::Path;

use qbz_audio_features::{AudioFeatures, Key, FEATURES_VERSION};
use rusqlite::{params, Connection, OptionalExtension, Row};

pub const DB_FILE: &str = "audio_features.db";

/// Store key for a track: the ISRC when known, so the same recording from
/// two sources is analysed once; otherwise source and native id.
pub fn item_key(isrc: Option<&str>, source: &str, native_id: &str) -> String {
    match isrc.map(str::trim).filter(|i| !i.is_empty()) {
        Some(isrc) => format!("isrc:{}", isrc.to_ascii_uppercase()),
        None => format!("{source}:{native_id}"),
    }
}

pub struct AudioFeatureStore {
    conn: Connection,
}

impl AudioFeatureStore {
    pub fn open_at(user_dir: &Path) -> Result<Self, String> {
        std::fs::create_dir_all(user_dir)
            .map_err(|e| format!("Failed to create data directory: {e}"))?;
        let conn = Connection::open(user_dir.join(DB_FILE))
            .map_err(|e| format!("Failed to open audio features: {e}"))?;
        Self::with_connection(conn)
    }

    pub fn open_in_memory() -> Result<Self, String> {
        let conn = Connection::open_in_memory()
            .map_err(|e| format!("Failed to open in-memory audio features: {e}"))?;
        Self::with_connection(conn)
    }

    fn with_connection(conn: Connection) -> Result<Self, String> {
        conn.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=2000;
             CREATE TABLE IF NOT EXISTS audio_features (
                 item_key          TEXT PRIMARY KEY,
                 version           INTEGER NOT NULL,
                 analysed_at       INTEGER NOT NULL,
                 analysed_secs     REAL NOT NULL,
                 bpm               REAL,
                 tempo_confidence  REAL NOT NULL,
                 loudness_lufs     REAL,
                 loudness_range_lu REAL,
                 rms_dbfs          REAL NOT NULL,
                 centroid_hz       REAL NOT NULL,
                 rolloff_hz        REAL NOT NULL,
                 zero_crossing     REAL NOT NULL,
                 chroma            BLOB NOT NULL,
                 key_tonic         INTEGER,
                 key_minor         INTEGER,
                 key_confidence    REAL
             );
             CREATE TABLE IF NOT EXISTS analysis_failures (
                 item_key  TEXT PRIMARY KEY,
                 failed_at INTEGER NOT NULL,
                 error     TEXT NOT NULL
             );",
        )
        .map_err(|e| format!("Failed to create audio features schema: {e}"))?;
        Ok(Self { conn })
    }

    /// Store features and clear an earlier failure of the same item.
    pub fn put(&self, key: &str, features: &AudioFeatures, now: i64) -> Result<(), String> {
        let write = |e: rusqlite::Error| format!("Failed to store audio features: {e}");
        let key_fields = features.key.map(|k| (i64::from(k.tonic), k.minor, f64::from(k.confidence)));
        self.conn
            .execute(
                "INSERT OR REPLACE INTO audio_features (
                    item_key, version, analysed_at, analysed_secs, bpm, tempo_confidence,
                    loudness_lufs, loudness_range_lu, rms_dbfs, centroid_hz, rolloff_hz,
                    zero_crossing, chroma, key_tonic, key_minor, key_confidence
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
                params![
                    key,
                    features.version,
                    now,
                    features.analysed_secs,
                    features.bpm,
                    features.tempo_confidence,
                    features.loudness_lufs,
                    features.loudness_range_lu,
                    finite_or(features.rms_dbfs, -200.0),
                    features.spectral_centroid_hz,
                    features.spectral_rolloff_hz,
                    features.zero_crossing_rate,
                    chroma_to_blob(&features.chroma),
                    key_fields.map(|k| k.0),
                    key_fields.map(|k| k.1),
                    key_fields.map(|k| k.2),
                ],
            )
            .map_err(write)?;
        self.conn
            .execute("DELETE FROM analysis_failures WHERE item_key = ?1", params![key])
            .map_err(write)?;
        Ok(())
    }

    pub fn mark_failed(&self, key: &str, error: &str, now: i64) -> Result<(), String> {
        self.conn
            .execute(
                "INSERT OR REPLACE INTO analysis_failures (item_key, failed_at, error)
                 VALUES (?1, ?2, ?3)",
                params![key, now, error],
            )
            .map(|_| ())
            .map_err(|e| format!("Failed to record analysis failure: {e}"))
    }

    /// Features of the current [`FEATURES_VERSION`]; older rows count as absent.
    pub fn get(&self, key: &str) -> Result<Option<AudioFeatures>, String> {
        self.conn
            .query_row(
                &format!("{SELECT_FEATURES} WHERE item_key = ?1 AND version = ?2"),
                params![key, FEATURES_VERSION],
                |row| features_from_row(row).map(|(_, features)| features),
            )
            .optional()
            .map_err(|e| format!("Failed to read audio features: {e}"))
    }

    /// Every current-version row, for similarity search.
    pub fn all(&self) -> Result<Vec<(String, AudioFeatures)>, String> {
        let mut stmt = self
            .conn
            .prepare(&format!("{SELECT_FEATURES} WHERE version = ?1"))
            .map_err(|e| format!("Failed to prepare audio features query: {e}"))?;
        let rows = stmt
            .query_map(params![FEATURES_VERSION], features_from_row)
            .map_err(|e| format!("Failed to read audio features: {e}"))?;
        Ok(rows.flatten().collect())
    }

    /// Keys that need no work now: analysed with the current version, or
    /// failed less than `retry_after_secs` ago.
    pub fn settled_keys(&self, now: i64, retry_after_secs: i64) -> Result<HashSet<String>, String> {
        let read = |e: rusqlite::Error| format!("Failed to read analysis state: {e}");
        let mut keys = HashSet::new();
        let mut done = self
            .conn
            .prepare("SELECT item_key FROM audio_features WHERE version = ?1")
            .map_err(read)?;
        for key in done.query_map(params![FEATURES_VERSION], |r| r.get::<_, String>(0)).map_err(read)? {
            keys.insert(key.map_err(read)?);
        }
        let mut failed = self
            .conn
            .prepare("SELECT item_key FROM analysis_failures WHERE failed_at > ?1")
            .map_err(read)?;
        let since = now.saturating_sub(retry_after_secs);
        for key in failed.query_map(params![since], |r| r.get::<_, String>(0)).map_err(read)? {
            keys.insert(key.map_err(read)?);
        }
        Ok(keys)
    }

    pub fn count(&self) -> Result<u64, String> {
        self.conn
            .query_row(
                "SELECT COUNT(*) FROM audio_features WHERE version = ?1",
                params![FEATURES_VERSION],
                |row| row.get::<_, i64>(0),
            )
            .map(|n| n as u64)
            .map_err(|e| format!("Failed to count audio features: {e}"))
    }
}

const SELECT_FEATURES: &str = "SELECT item_key, version, analysed_secs, bpm, tempo_confidence,
    loudness_lufs, loudness_range_lu, rms_dbfs, centroid_hz, rolloff_hz, zero_crossing,
    chroma, key_tonic, key_minor, key_confidence FROM audio_features";

fn features_from_row(row: &Row<'_>) -> rusqlite::Result<(String, AudioFeatures)> {
    let tonic: Option<i64> = row.get(12)?;
    let minor: Option<bool> = row.get(13)?;
    let key_confidence: Option<f64> = row.get(14)?;
    let key = match (tonic, minor) {
        (Some(tonic), Some(minor)) => Some(Key {
            tonic: tonic.clamp(0, 11) as u8,
            minor,
            confidence: key_confidence.unwrap_or(0.0) as f32,
        }),
        _ => None,
    };
    let features = AudioFeatures {
        version: row.get(1)?,
        analysed_secs: row.get::<_, f64>(2)? as f32,
        bpm: row.get::<_, Option<f64>>(3)?.map(|v| v as f32),
        tempo_confidence: row.get::<_, f64>(4)? as f32,
        loudness_lufs: row.get::<_, Option<f64>>(5)?.map(|v| v as f32),
        loudness_range_lu: row.get::<_, Option<f64>>(6)?.map(|v| v as f32),
        rms_dbfs: row.get::<_, f64>(7)? as f32,
        spectral_centroid_hz: row.get::<_, f64>(8)? as f32,
        spectral_rolloff_hz: row.get::<_, f64>(9)? as f32,
        zero_crossing_rate: row.get::<_, f64>(10)? as f32,
        chroma: chroma_from_blob(&row.get::<_, Vec<u8>>(11)?),
        key,
    };
    Ok((row.get(0)?, features))
}

/// SQLite REAL cannot hold -inf (digital silence has rms -inf dBFS).
fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        fallback
    }
}

fn chroma_to_blob(chroma: &[f32; 12]) -> Vec<u8> {
    chroma.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// All zeros for a blob of the wrong length.
fn chroma_from_blob(blob: &[u8]) -> [f32; 12] {
    let mut chroma = [0.0f32; 12];
    if blob.len() != 48 {
        return chroma;
    }
    for (slot, bytes) in chroma.iter_mut().zip(blob.chunks_exact(4)) {
        *slot = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    }
    chroma
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: i64 = 1_000_000_000;

    fn features() -> AudioFeatures {
        let mut chroma = [0.0; 12];
        chroma[9] = 1.0;
        AudioFeatures {
            version: FEATURES_VERSION,
            analysed_secs: 90.0,
            bpm: Some(128.0),
            tempo_confidence: 0.8,
            loudness_lufs: Some(-14.0),
            loudness_range_lu: Some(5.5),
            rms_dbfs: -16.0,
            spectral_centroid_hz: 1_500.0,
            spectral_rolloff_hz: 4_000.0,
            zero_crossing_rate: 0.05,
            chroma,
            key: Some(Key {
                tonic: 9,
                minor: true,
                confidence: 0.2,
            }),
        }
    }

    #[test]
    fn item_key_prefers_the_isrc() {
        assert_eq!(item_key(Some(" usrc1 "), "local", "7"), "isrc:USRC1");
        assert_eq!(item_key(Some(""), "local", "7"), "local:7");
        assert_eq!(item_key(None, "qobuz", "42"), "qobuz:42");
    }

    #[test]
    fn features_round_trip() {
        let store = AudioFeatureStore::open_in_memory().unwrap();
        store.put("isrc:X", &features(), NOW).unwrap();
        assert_eq!(store.get("isrc:X").unwrap(), Some(features()));
        assert_eq!(store.get("isrc:Y").unwrap(), None);
        assert_eq!(store.count().unwrap(), 1);
        assert_eq!(store.all().unwrap(), vec![("isrc:X".to_string(), features())]);
    }

    #[test]
    fn silence_round_trips_without_infinity() {
        let store = AudioFeatureStore::open_in_memory().unwrap();
        let silent = AudioFeatures {
            rms_dbfs: f32::NEG_INFINITY,
            loudness_lufs: None,
            bpm: None,
            key: None,
            ..features()
        };
        store.put("local:1", &silent, NOW).unwrap();
        let read = store.get("local:1").unwrap().unwrap();
        assert_eq!(read.rms_dbfs, -200.0);
        assert_eq!(read.key, None);
    }

    #[test]
    fn old_versions_count_as_not_analysed() {
        let store = AudioFeatureStore::open_in_memory().unwrap();
        let old = AudioFeatures {
            version: FEATURES_VERSION - 1,
            ..features()
        };
        store.put("isrc:OLD", &old, NOW).unwrap();
        assert_eq!(store.get("isrc:OLD").unwrap(), None);
        assert!(!store.settled_keys(NOW, 0).unwrap().contains("isrc:OLD"));
    }

    #[test]
    fn failures_settle_until_the_retry_time() {
        let store = AudioFeatureStore::open_in_memory().unwrap();
        store.mark_failed("local:bad", "no decoder", NOW).unwrap();
        assert!(store.settled_keys(NOW + 10, 100).unwrap().contains("local:bad"));
        assert!(!store.settled_keys(NOW + 1_000, 100).unwrap().contains("local:bad"));
    }

    #[test]
    fn a_success_clears_an_earlier_failure() {
        let store = AudioFeatureStore::open_in_memory().unwrap();
        store.mark_failed("local:2", "busy", NOW).unwrap();
        store.put("local:2", &features(), NOW + 5).unwrap();
        let settled = store.settled_keys(NOW + 10_000, 100).unwrap();
        assert!(settled.contains("local:2"));
    }
}
