//! Co-play: what the user plays together, from the listen log only.
//!
//! A session is a run of listens with less than [`SESSION_GAP_SECS`] between
//! one listen's end and the next listen's start. Two plays that are close in
//! one session are evidence that the tracks (and their artists) go together.
//! No network is used, so this also works with "own data only".

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use async_trait::async_trait;
use qbz_reco_engine::{
    Candidate, CandidateKey, Neighbour, RetrieveError, Retriever, Scored, Seed, Signal,
};
use qbz_text_utils::artist_key::normalize_artist_key;

use crate::listen_log::{is_play, is_skip, ListenRow};

pub const SESSION_GAP_SECS: i64 = 30 * 60;
/// Plays further apart than this many positions do not count as co-played.
pub const WINDOW: usize = 5;

#[derive(Debug, Clone)]
struct Play {
    key: CandidateKey,
    artist: String,
    artist_key: String,
    title: String,
    isrc: Option<String>,
    recording_mbid: Option<String>,
}

impl Play {
    fn from_row(row: &ListenRow) -> Self {
        Self {
            key: name_key(&row.artist, &row.title),
            artist: row.artist.clone(),
            artist_key: normalize_artist_key(&row.artist),
            title: row.title.clone(),
            isrc: row.isrc.clone(),
            recording_mbid: row.recording_mbid.clone(),
        }
    }

    fn to_candidate(&self) -> Candidate {
        Candidate {
            artist: self.artist.clone(),
            title: self.title.clone(),
            isrc: self.isrc.clone(),
            recording_mbid: self.recording_mbid.clone(),
            signals: Default::default(),
        }
    }
}

/// Co-play identity is always artist + title, so the same song from two
/// sources (one with an ISRC, one without) is one track.
pub(crate) fn name_key(artist: &str, title: &str) -> CandidateKey {
    CandidateKey::Name {
        artist: normalize_artist_key(artist),
        title: normalize_artist_key(title),
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Outcomes {
    plays: u32,
    skips: u32,
}

impl Outcomes {
    /// Share of plays among plays and skips; 1.0 without skips.
    fn play_ratio(self) -> f32 {
        let total = self.plays + self.skips;
        if total == 0 {
            return 1.0;
        }
        self.plays as f32 / total as f32
    }
}

/// Sessions of plays plus per-track play and skip counts.
#[derive(Debug, Clone, Default)]
pub struct CoPlayIndex {
    sessions: Vec<Vec<Play>>,
    /// Where each track was played: (session, position).
    positions: HashMap<CandidateKey, Vec<(usize, usize)>>,
    outcomes: HashMap<CandidateKey, Outcomes>,
}

impl CoPlayIndex {
    /// Rows may come in any order. Rows that are neither a play nor a skip
    /// only mark session boundaries.
    pub fn build(rows: &[ListenRow]) -> Self {
        let mut sorted: Vec<&ListenRow> = rows.iter().collect();
        sorted.sort_by_key(|row| (row.started_at, row.id));

        let mut index = Self::default();
        let mut current: Vec<Play> = Vec::new();
        let mut previous_end: Option<i64> = None;
        for row in sorted {
            let gap_too_long = previous_end.is_some_and(|end| row.started_at - end > SESSION_GAP_SECS);
            if gap_too_long {
                index.push_session(std::mem::take(&mut current));
            }
            previous_end = Some(row_end(row));
            index.count_outcome(row);
            if is_play(row.played_ms, row.duration_ms) {
                current.push(Play::from_row(row));
            }
        }
        index.push_session(current);
        index
    }

    pub fn is_empty(&self) -> bool {
        self.sessions.is_empty()
    }

    fn count_outcome(&mut self, row: &ListenRow) {
        let key = name_key(&row.artist, &row.title);
        let outcomes = self.outcomes.entry(key).or_default();
        if is_play(row.played_ms, row.duration_ms) {
            outcomes.plays += 1;
        } else if is_skip(row.end_reason, row.played_ms, row.duration_ms) {
            outcomes.skips += 1;
        }
    }

    fn push_session(&mut self, session: Vec<Play>) {
        if session.len() < 2 {
            return;
        }
        let number = self.sessions.len();
        for (position, play) in session.iter().enumerate() {
            self.positions
                .entry(play.key.clone())
                .or_default()
                .push((number, position));
        }
        self.sessions.push(session);
    }

    /// Tracks played near the seeds, best first, scores scaled to 0.0..=1.0.
    /// A seed without a title anchors on every play of that artist.
    pub fn similar_tracks(&self, seeds: &[Seed], limit: usize) -> Vec<Scored> {
        let anchors = self.anchors(seeds);
        let anchor_keys: HashSet<&CandidateKey> = anchors
            .iter()
            .map(|(session, position, _)| &self.sessions[*session][*position].key)
            .collect();

        let mut scores: HashMap<&CandidateKey, (f32, &Play)> = HashMap::new();
        for (session, position, weight) in &anchors {
            for (other, distance) in self.neighbours(*session, *position) {
                if anchor_keys.contains(&other.key) {
                    continue;
                }
                let entry = scores.entry(&other.key).or_insert((0.0, other));
                entry.0 += weight / distance as f32;
            }
        }

        let mut ranked: Vec<(f32, &Play)> = scores
            .into_iter()
            .map(|(key, (score, play))| (score * self.play_ratio(key), play))
            .filter(|(score, _)| *score > 0.0)
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.key.cmp(&b.1.key)));
        let best = ranked.first().map(|(score, _)| *score).unwrap_or(1.0);
        ranked
            .into_iter()
            .take(limit)
            .map(|(score, play)| Scored {
                candidate: play.to_candidate(),
                score: score / best,
            })
            .collect()
    }

    /// Per artist, the artists played close to it, strongest first and
    /// scaled so the strongest is 1.0. Output is sorted by artist key.
    pub fn artist_edges(&self, max_neighbours: usize) -> Vec<(Neighbour, Vec<Neighbour>)> {
        let mut weights: HashMap<&str, HashMap<&str, f32>> = HashMap::new();
        let mut names: HashMap<&str, &str> = HashMap::new();
        for (number, session) in self.sessions.iter().enumerate() {
            for (position, play) in session.iter().enumerate() {
                names.insert(&play.artist_key, &play.artist);
                for (other, distance) in self.neighbours(number, position) {
                    if other.artist_key == play.artist_key || other.artist_key.is_empty() {
                        continue;
                    }
                    *weights
                        .entry(&play.artist_key)
                        .or_default()
                        .entry(&other.artist_key)
                        .or_insert(0.0) += 1.0 / distance as f32;
                }
            }
        }

        let mut edges: Vec<(Neighbour, Vec<Neighbour>)> = weights
            .into_iter()
            .filter(|(from, _)| !from.is_empty())
            .map(|(from, targets)| {
                let neighbours = top_neighbours(targets, &names, max_neighbours);
                (neighbour(from, &names, 1.0), neighbours)
            })
            .collect();
        edges.sort_by(|a, b| a.0.key.cmp(&b.0.key));
        edges
    }

    fn anchors(&self, seeds: &[Seed]) -> Vec<(usize, usize, f32)> {
        let mut anchors = Vec::new();
        for seed in seeds.iter().filter(|seed| seed.weight > 0.0) {
            match &seed.title {
                Some(title) => {
                    let key = name_key(&seed.artist, title);
                    for (session, position) in self.positions.get(&key).into_iter().flatten() {
                        anchors.push((*session, *position, seed.weight));
                    }
                }
                None => {
                    let artist_key = normalize_artist_key(&seed.artist);
                    for (session, plays) in self.sessions.iter().enumerate() {
                        for (position, play) in plays.iter().enumerate() {
                            if play.artist_key == artist_key {
                                anchors.push((session, position, seed.weight));
                            }
                        }
                    }
                }
            }
        }
        anchors
    }

    /// Plays within [`WINDOW`] positions of `(session, position)`, with their
    /// distance (1 = adjacent).
    fn neighbours(&self, session: usize, position: usize) -> impl Iterator<Item = (&Play, usize)> {
        let plays = &self.sessions[session];
        let start = position.saturating_sub(WINDOW);
        let end = (position + WINDOW).min(plays.len().saturating_sub(1));
        (start..=end)
            .filter(move |other| *other != position)
            .map(move |other| (&plays[other], other.abs_diff(position)))
    }

    fn play_ratio(&self, key: &CandidateKey) -> f32 {
        self.outcomes.get(key).copied().unwrap_or_default().play_ratio()
    }
}

fn row_end(row: &ListenRow) -> i64 {
    row.ended_at
        .unwrap_or(row.started_at + (row.played_ms / 1_000) as i64)
}

fn neighbour(key: &str, names: &HashMap<&str, &str>, weight: f32) -> Neighbour {
    Neighbour {
        key: key.to_string(),
        name: names.get(key).copied().unwrap_or(key).to_string(),
        weight,
    }
}

fn top_neighbours(
    targets: HashMap<&str, f32>,
    names: &HashMap<&str, &str>,
    max_neighbours: usize,
) -> Vec<Neighbour> {
    let mut sorted: Vec<(&str, f32)> = targets.into_iter().collect();
    sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let best = sorted.first().map(|(_, w)| *w).unwrap_or(1.0);
    sorted
        .into_iter()
        .take(max_neighbours)
        .map(|(key, weight)| neighbour(key, names, weight / best))
        .collect()
}

/// Engine retriever over a prebuilt [`CoPlayIndex`].
pub struct CoPlayRetriever {
    index: Arc<CoPlayIndex>,
}

impl CoPlayRetriever {
    pub fn new(index: Arc<CoPlayIndex>) -> Self {
        Self { index }
    }
}

#[async_trait]
impl Retriever for CoPlayRetriever {
    fn signal(&self) -> Signal {
        Signal::CoPlay
    }

    fn name(&self) -> &str {
        "co-play"
    }

    async fn retrieve(&self, seeds: &[Seed], limit: usize) -> Result<Vec<Scored>, RetrieveError> {
        Ok(self.index.similar_tracks(seeds, limit))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::listen_log::EndReason;

    const MIN: i64 = 60;

    /// A 3-minute track that started at `minute` and played through.
    fn play(artist: &str, title: &str, minute: i64) -> ListenRow {
        row(artist, title, minute, EndReason::Natural, 180_000)
    }

    fn skip(artist: &str, title: &str, minute: i64) -> ListenRow {
        row(artist, title, minute, EndReason::Skip, 5_000)
    }

    fn row(artist: &str, title: &str, minute: i64, reason: EndReason, played_ms: u64) -> ListenRow {
        let started_at = minute * MIN;
        ListenRow {
            id: minute,
            app_session_id: "s".into(),
            origin_id: "o".into(),
            source: "qobuz".into(),
            source_item_id: format!("{artist}-{title}"),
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
            duration_ms: 180_000,
            started_at,
            ended_at: Some(started_at + (played_ms / 1_000) as i64),
            played_ms,
            end_position_ms: None,
            end_reason: Some(reason),
            context_kind: String::new(),
            context_id: String::new(),
            bit_depth: None,
            sample_rate: None,
            output_backend: None,
        }
    }

    fn track_seed(artist: &str, title: &str) -> Seed {
        Seed {
            artist: artist.into(),
            title: Some(title.into()),
            isrc: None,
            weight: 1.0,
        }
    }

    fn titles(scored: &[Scored]) -> Vec<&str> {
        scored.iter().map(|s| s.candidate.title.as_str()).collect()
    }

    #[test]
    fn closer_plays_score_higher_and_the_seed_is_left_out() {
        let index = CoPlayIndex::build(&[
            play("A", "seed", 0),
            play("B", "next", 3),
            play("C", "later", 6),
        ]);
        let scored = index.similar_tracks(&[track_seed("A", "seed")], 10);
        assert_eq!(titles(&scored), vec!["next", "later"]);
        assert_eq!(scored[0].score, 1.0);
        assert!((scored[1].score - 0.5).abs() < 1e-6);
    }

    #[test]
    fn a_long_gap_starts_a_new_session() {
        let index = CoPlayIndex::build(&[
            play("A", "seed", 0),
            play("B", "same session", 3),
            play("C", "next day", 3 + 31 + 3),
        ]);
        let scored = index.similar_tracks(&[track_seed("A", "seed")], 10);
        assert_eq!(titles(&scored), vec!["same session"]);
    }

    #[test]
    fn often_skipped_tracks_lose_score() {
        let index = CoPlayIndex::build(&[
            play("A", "seed", 0),
            play("B", "liked", 3),
            play("C", "disliked", 6),
            play("C", "liked too", 9),
            skip("C", "disliked", 12),
            skip("C", "disliked", 13),
            skip("C", "disliked", 14),
        ]);
        let scored = index.similar_tracks(&[track_seed("A", "seed")], 10);
        let disliked = scored.iter().find(|s| s.candidate.title == "disliked").unwrap();
        // Raw 0.5 (distance 2) times play ratio 1/4, relative to "liked" at 1.0.
        assert!((disliked.score - 0.125).abs() < 1e-6, "{}", disliked.score);
    }

    #[test]
    fn spelling_differences_between_sources_are_one_track() {
        let index = CoPlayIndex::build(&[play("Beyoncé", "Halo", 0), play("B", "next", 3)]);
        let scored = index.similar_tracks(&[track_seed("BEYONCE", "halo")], 10);
        assert_eq!(titles(&scored), vec!["next"]);
    }

    #[test]
    fn an_artist_seed_anchors_on_all_their_plays() {
        let index = CoPlayIndex::build(&[
            play("A", "one", 0),
            play("B", "after one", 3),
            play("X", "gap filler", 60),
            play("A", "two", 63),
            play("C", "after two", 66),
        ]);
        let seed = Seed {
            artist: "a".into(),
            title: None,
            isrc: None,
            weight: 1.0,
        };
        let mut found = titles(&index.similar_tracks(&[seed], 10))
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>();
        found.sort();
        assert_eq!(found, vec!["after one", "after two", "gap filler"]);
    }

    #[test]
    fn artist_edges_link_artists_played_together() {
        let index = CoPlayIndex::build(&[
            play("A", "1", 0),
            play("B", "1", 3),
            play("C", "1", 6),
            play("A", "2", 9),
        ]);
        let edges = index.artist_edges(10);
        let (from, neighbours) = edges.iter().find(|(from, _)| from.key == "b").unwrap();
        assert_eq!(from.name, "B");
        let keys: Vec<&str> = neighbours.iter().map(|n| n.key.as_str()).collect();
        assert_eq!(keys, vec!["a", "c"]);
        assert_eq!(neighbours[0].weight, 1.0);
        assert!(neighbours.iter().all(|n| n.key != "b"));
    }

    #[test]
    fn single_play_sessions_and_empty_logs_give_nothing() {
        assert!(CoPlayIndex::build(&[]).is_empty());
        let index = CoPlayIndex::build(&[play("A", "alone", 0)]);
        assert!(index.is_empty());
        assert!(index.artist_edges(10).is_empty());
    }
}
