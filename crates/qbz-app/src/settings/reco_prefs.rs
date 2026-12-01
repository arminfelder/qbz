//! Per-user store for the Recommendations settings
//! (`<user>/recommendation_settings.db`).
//!
//! One row holds the settings as JSON. Fields missing from an older row
//! take their defaults, so a new setting needs no schema change. This is a
//! separate file on purpose: `discover_prefs.db` is rewritten by the frozen
//! Slint build, which drops keys it does not know.

use std::path::Path;

use rusqlite::{params, Connection, OptionalExtension};

use crate::taste::prefs::RecoPrefs;

pub const DB_FILE: &str = "recommendation_settings.db";

pub struct RecoPrefsStore {
    conn: Connection,
}

impl RecoPrefsStore {
    pub fn new_at(base_dir: &Path) -> Result<Self, String> {
        std::fs::create_dir_all(base_dir)
            .map_err(|e| format!("Failed to create data directory: {e}"))?;
        let conn = Connection::open(base_dir.join(DB_FILE))
            .map_err(|e| format!("Failed to open recommendation settings: {e}"))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=1000;
             CREATE TABLE IF NOT EXISTS reco_prefs (
                 id    INTEGER PRIMARY KEY CHECK (id = 1),
                 prefs TEXT NOT NULL
             );",
        )
        .map_err(|e| format!("Failed to create recommendation settings table: {e}"))?;
        Ok(Self { conn })
    }

    /// Defaults when nothing is stored or the stored JSON is unreadable.
    pub fn load(&self) -> RecoPrefs {
        let stored: Option<String> = self
            .conn
            .query_row("SELECT prefs FROM reco_prefs WHERE id = 1", [], |row| row.get(0))
            .optional()
            .unwrap_or_else(|e| {
                log::warn!("[reco-prefs] read failed: {e}");
                None
            });
        let Some(json) = stored else {
            return RecoPrefs::default();
        };
        match serde_json::from_str::<RecoPrefs>(&json) {
            Ok(prefs) => prefs.normalized(),
            Err(e) => {
                log::warn!("[reco-prefs] stored settings unreadable, using defaults: {e}");
                RecoPrefs::default()
            }
        }
    }

    /// Stores the normalized form and returns it.
    pub fn save(&self, prefs: &RecoPrefs) -> Result<RecoPrefs, String> {
        let prefs = prefs.clone().normalized();
        let json = serde_json::to_string(&prefs)
            .map_err(|e| format!("Failed to encode recommendation settings: {e}"))?;
        self.conn
            .execute(
                "INSERT INTO reco_prefs (id, prefs) VALUES (1, ?1)
                 ON CONFLICT(id) DO UPDATE SET prefs = excluded.prefs",
                params![json],
            )
            .map_err(|e| format!("Failed to save recommendation settings: {e}"))?;
        Ok(prefs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::taste::prefs::{RepeatWindow, Variety};

    #[test]
    fn a_fresh_store_gives_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let store = RecoPrefsStore::new_at(dir.path()).unwrap();
        assert_eq!(store.load(), RecoPrefs::default());
    }

    #[test]
    fn saved_settings_survive_reopening() {
        let dir = tempfile::tempdir().unwrap();
        let prefs = RecoPrefs {
            familiar_percent: 50,
            variety: Variety::High,
            repeat_window: RepeatWindow::Month,
            ..RecoPrefs::default()
        };
        RecoPrefsStore::new_at(dir.path()).unwrap().save(&prefs).unwrap();
        let reopened = RecoPrefsStore::new_at(dir.path()).unwrap();
        assert_eq!(reopened.load(), prefs);
    }

    #[test]
    fn save_normalizes_out_of_range_values() {
        let dir = tempfile::tempdir().unwrap();
        let store = RecoPrefsStore::new_at(dir.path()).unwrap();
        let saved = store
            .save(&RecoPrefs {
                tracks_per_artist: 9,
                ..RecoPrefs::default()
            })
            .unwrap();
        assert_eq!(saved.tracks_per_artist, 4);
        assert_eq!(store.load().tracks_per_artist, 4);
    }

    #[test]
    fn unreadable_json_falls_back_to_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let store = RecoPrefsStore::new_at(dir.path()).unwrap();
        store
            .conn
            .execute("INSERT INTO reco_prefs (id, prefs) VALUES (1, 'not json')", [])
            .unwrap();
        assert_eq!(store.load(), RecoPrefs::default());
    }
}
