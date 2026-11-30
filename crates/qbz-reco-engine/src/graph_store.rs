//! Persistent artist similarity edges, one set per (artist, source).
//!
//! A source refresh replaces every edge of that artist from that source, so
//! an artist that stops being "similar" disappears. Expired edges are kept
//! until the next refresh but are not loaded into the graph.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use rusqlite::{params, Connection, OptionalExtension};

use crate::graph::{Edge, EdgeSource};

pub const SCHEMA_VERSION: i64 = 1;

pub struct GraphStore {
    conn: Connection,
}

/// A neighbour as a source reports it.
#[derive(Debug, Clone, PartialEq)]
pub struct Neighbour {
    pub key: String,
    pub name: String,
    pub weight: f32,
}

/// Maximum age per source, in seconds. A missing source never expires.
pub type SourceTtls = BTreeMap<EdgeSource, i64>;

pub fn default_ttls() -> SourceTtls {
    const DAY: i64 = 86_400;
    BTreeMap::from([
        (EdgeSource::LastFm, 30 * DAY),
        (EdgeSource::MusicBrainz, 90 * DAY),
        (EdgeSource::Tags, 30 * DAY),
        (EdgeSource::Qobuz, 30 * DAY),
        (EdgeSource::CoPlay, 7 * DAY),
    ])
}

impl GraphStore {
    pub fn open(path: &Path) -> Result<Self, String> {
        let conn = Connection::open(path).map_err(|e| format!("Failed to open artist graph: {e}"))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=2000;",
        )
        .map_err(|e| format!("Failed to set artist graph pragmas: {e}"))?;
        Self::with_connection(conn)
    }

    pub fn open_in_memory() -> Result<Self, String> {
        let conn = Connection::open_in_memory()
            .map_err(|e| format!("Failed to open in-memory artist graph: {e}"))?;
        Self::with_connection(conn)
    }

    fn with_connection(conn: Connection) -> Result<Self, String> {
        conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS graph_meta (
                key   TEXT PRIMARY KEY,
                value TEXT
            );
            CREATE TABLE IF NOT EXISTS artists (
                artist_key TEXT PRIMARY KEY,
                name       TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS edges (
                from_key TEXT NOT NULL,
                to_key   TEXT NOT NULL,
                source   TEXT NOT NULL,
                weight   REAL NOT NULL,
                PRIMARY KEY (from_key, source, to_key)
            );
            CREATE TABLE IF NOT EXISTS fetches (
                artist_key TEXT NOT NULL,
                source     TEXT NOT NULL,
                fetched_at INTEGER NOT NULL,
                PRIMARY KEY (artist_key, source)
            );
            "#,
        )
        .map_err(|e| format!("Failed to create artist graph schema: {e}"))?;
        let store = Self { conn };
        store.check_version()?;
        Ok(store)
    }

    fn check_version(&self) -> Result<(), String> {
        let current: Option<String> = self
            .conn
            .query_row(
                "SELECT value FROM graph_meta WHERE key = 'schema_version'",
                [],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| format!("Failed to read artist graph version: {e}"))?;
        match current.and_then(|v| v.parse::<i64>().ok()) {
            None => self
                .conn
                .execute(
                    "INSERT OR REPLACE INTO graph_meta (key, value) VALUES ('schema_version', ?1)",
                    params![SCHEMA_VERSION.to_string()],
                )
                .map(|_| ())
                .map_err(|e| format!("Failed to write artist graph version: {e}")),
            Some(v) if v > SCHEMA_VERSION => Err(format!(
                "artist graph schema {v} is newer than this build ({SCHEMA_VERSION})"
            )),
            Some(_) => Ok(()),
        }
    }

    /// Replace all edges of `from` that came from `source`, and record the
    /// fetch time. An empty `neighbours` list is a valid answer ("no similar
    /// artists"): it clears the edges and still counts as fetched.
    pub fn replace_edges(
        &mut self,
        from: &Neighbour,
        source: EdgeSource,
        neighbours: &[Neighbour],
        fetched_at: i64,
    ) -> Result<(), String> {
        let tx = self
            .conn
            .transaction()
            .map_err(|e| format!("Failed to start artist graph write: {e}"))?;
        let write = |e: rusqlite::Error| format!("Failed to write artist graph: {e}");
        upsert_artist(&tx, &from.key, &from.name).map_err(write)?;
        tx.execute(
            "DELETE FROM edges WHERE from_key = ?1 AND source = ?2",
            params![from.key, source.as_str()],
        )
        .map_err(write)?;
        for neighbour in neighbours {
            if neighbour.key.is_empty() || neighbour.key == from.key {
                continue;
            }
            upsert_artist(&tx, &neighbour.key, &neighbour.name).map_err(write)?;
            tx.execute(
                "INSERT OR REPLACE INTO edges (from_key, to_key, source, weight)
                 VALUES (?1, ?2, ?3, ?4)",
                params![from.key, neighbour.key, source.as_str(), neighbour.weight],
            )
            .map_err(write)?;
        }
        tx.execute(
            "INSERT OR REPLACE INTO fetches (artist_key, source, fetched_at) VALUES (?1, ?2, ?3)",
            params![from.key, source.as_str(), fetched_at],
        )
        .map_err(write)?;
        tx.commit().map_err(write)
    }

    /// The subset of `artist_keys` whose `source` data is missing or older
    /// than `ttl_secs`, in input order. This is the refresh work list.
    pub fn stale_artists(
        &self,
        artist_keys: &[String],
        source: EdgeSource,
        now: i64,
        ttl_secs: i64,
    ) -> Result<Vec<String>, String> {
        let mut stmt = self
            .conn
            .prepare("SELECT fetched_at FROM fetches WHERE artist_key = ?1 AND source = ?2")
            .map_err(|e| format!("Failed to prepare fetch query: {e}"))?;
        let mut stale = Vec::new();
        for key in artist_keys {
            let fetched_at: Option<i64> = stmt
                .query_row(params![key, source.as_str()], |row| row.get(0))
                .optional()
                .map_err(|e| format!("Failed to read fetch time: {e}"))?;
            let fresh = fetched_at.is_some_and(|at| now.saturating_sub(at) < ttl_secs);
            if !fresh {
                stale.push(key.clone());
            }
        }
        Ok(stale)
    }

    /// Edges whose source fetch is still within its TTL.
    pub fn live_edges(&self, now: i64, ttls: &SourceTtls) -> Result<Vec<Edge>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT e.from_key, e.to_key, e.source, e.weight, f.fetched_at
                 FROM edges e
                 JOIN fetches f ON f.artist_key = e.from_key AND f.source = e.source",
            )
            .map_err(|e| format!("Failed to prepare edge query: {e}"))?;
        let rows = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, f64>(3)?,
                    row.get::<_, i64>(4)?,
                ))
            })
            .map_err(|e| format!("Failed to query edges: {e}"))?;
        let mut edges = Vec::new();
        for (from, to, source_word, weight, fetched_at) in rows.flatten() {
            let Some(source) = EdgeSource::parse(&source_word) else {
                continue;
            };
            let expired = ttls
                .get(&source)
                .is_some_and(|ttl| now.saturating_sub(fetched_at) >= *ttl);
            if expired {
                continue;
            }
            edges.push(Edge {
                from,
                to,
                source,
                weight: weight as f32,
            });
        }
        Ok(edges)
    }

    /// Display names for artist keys; keys without a stored name are absent.
    pub fn names(&self, keys: &[String]) -> Result<HashMap<String, String>, String> {
        let mut stmt = self
            .conn
            .prepare("SELECT name FROM artists WHERE artist_key = ?1")
            .map_err(|e| format!("Failed to prepare name query: {e}"))?;
        let mut names = HashMap::new();
        for key in keys {
            let name: Option<String> = stmt
                .query_row(params![key], |row| row.get(0))
                .optional()
                .map_err(|e| format!("Failed to read artist name: {e}"))?;
            if let Some(name) = name {
                names.insert(key.clone(), name);
            }
        }
        Ok(names)
    }
}

fn upsert_artist(conn: &Connection, key: &str, name: &str) -> rusqlite::Result<usize> {
    conn.execute(
        "INSERT INTO artists (artist_key, name) VALUES (?1, ?2)
         ON CONFLICT(artist_key) DO UPDATE SET name = excluded.name",
        params![key, name],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: i64 = 1_000_000_000;
    const DAY: i64 = 86_400;

    fn artist(key: &str) -> Neighbour {
        Neighbour {
            key: key.into(),
            name: key.to_uppercase(),
            weight: 1.0,
        }
    }

    fn near(key: &str, weight: f32) -> Neighbour {
        Neighbour {
            weight,
            ..artist(key)
        }
    }

    fn targets(edges: &[Edge]) -> Vec<&str> {
        let mut list: Vec<&str> = edges.iter().map(|e| e.to.as_str()).collect();
        list.sort();
        list
    }

    #[test]
    fn a_refresh_replaces_only_that_source() {
        let mut store = GraphStore::open_in_memory().unwrap();
        let a = artist("a");
        store.replace_edges(&a, EdgeSource::LastFm, &[near("b", 0.9), near("c", 0.5)], NOW).unwrap();
        store.replace_edges(&a, EdgeSource::MusicBrainz, &[near("d", 0.7)], NOW).unwrap();
        store.replace_edges(&a, EdgeSource::LastFm, &[near("e", 0.4)], NOW).unwrap();
        let edges = store.live_edges(NOW, &default_ttls()).unwrap();
        assert_eq!(targets(&edges), vec!["d", "e"]);
    }

    #[test]
    fn expired_edges_are_not_loaded() {
        let mut store = GraphStore::open_in_memory().unwrap();
        store.replace_edges(&artist("a"), EdgeSource::CoPlay, &[near("b", 1.0)], NOW - 8 * DAY).unwrap();
        store.replace_edges(&artist("a"), EdgeSource::LastFm, &[near("c", 1.0)], NOW - 8 * DAY).unwrap();
        let edges = store.live_edges(NOW, &default_ttls()).unwrap();
        assert_eq!(targets(&edges), vec!["c"]);
    }

    #[test]
    fn stale_artists_lists_missing_and_old_fetches_in_input_order() {
        let mut store = GraphStore::open_in_memory().unwrap();
        store.replace_edges(&artist("fresh"), EdgeSource::LastFm, &[], NOW - DAY).unwrap();
        store.replace_edges(&artist("old"), EdgeSource::LastFm, &[], NOW - 40 * DAY).unwrap();
        let keys: Vec<String> = ["new", "fresh", "old"].iter().map(|k| k.to_string()).collect();
        let stale = store.stale_artists(&keys, EdgeSource::LastFm, NOW, 30 * DAY).unwrap();
        assert_eq!(stale, vec!["new", "old"]);
    }

    #[test]
    fn self_edges_and_empty_keys_are_not_stored() {
        let mut store = GraphStore::open_in_memory().unwrap();
        store
            .replace_edges(&artist("a"), EdgeSource::LastFm, &[near("a", 1.0), near("", 1.0)], NOW)
            .unwrap();
        assert!(store.live_edges(NOW, &default_ttls()).unwrap().is_empty());
    }

    #[test]
    fn names_follow_the_latest_spelling() {
        let mut store = GraphStore::open_in_memory().unwrap();
        let first = Neighbour {
            name: "Beyonce".into(),
            ..artist("beyonce")
        };
        let second = Neighbour {
            name: "Beyoncé".into(),
            ..artist("beyonce")
        };
        store.replace_edges(&first, EdgeSource::LastFm, &[], NOW).unwrap();
        store.replace_edges(&artist("x"), EdgeSource::LastFm, &[second], NOW).unwrap();
        let names = store.names(&["beyonce".to_string(), "ghost".to_string()]).unwrap();
        assert_eq!(names.get("beyonce").map(String::as_str), Some("Beyoncé"));
        assert!(!names.contains_key("ghost"));
    }

    #[test]
    fn reopening_a_file_keeps_the_edges() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("graph.db");
        {
            let mut store = GraphStore::open(&path).unwrap();
            store.replace_edges(&artist("a"), EdgeSource::LastFm, &[near("b", 1.0)], NOW).unwrap();
        }
        let store = GraphStore::open(&path).unwrap();
        assert_eq!(store.live_edges(NOW, &default_ttls()).unwrap().len(), 1);
    }
}
