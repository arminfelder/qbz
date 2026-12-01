//! DailyQ built by the reco engine.
//!
//! Two sources go into the engine: the Qobuz `/dynamic/suggest` list (new
//! music) and co-play from the listen log (session neighbours of what the
//! user played lately). Co-play tracks are capped at [`FAMILIAR_SHARE`] of
//! the mix, so the mix still brings new music. The engine adds blacklist
//! exclusion, the skip penalty and artist spread.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use async_trait::async_trait;
use qbz_models::source::carries_qobuz_track_id;
use qbz_models::{Track, TrackToAnalyse};
use qbz_reco_engine::{
    Candidate, CandidateKey, DiversityParams, Engine, Exclusions, LinearRanker, Request,
    Resolver, RetrieveError, Retriever, Scored, Seed, Signal,
};
use qbz_text_utils::artist_key::normalize_artist_key;

use super::coplay::{name_key, CoPlayIndex, CoPlayRetriever};
use crate::listen_log::{is_play, ListenRow};

pub const DAILY_COUNT: usize = 50;
pub const FAMILIAR_SHARE: f32 = 0.3;
/// Tracks played this recently are not in the mix.
pub const RECENT_EXCLUSION_SECS: i64 = 24 * 60 * 60;
/// Below this many engine results, the plain Qobuz list is used instead.
pub const MIN_ENGINE_RESULTS: usize = 10;
const COPLAY_SEEDS: usize = 20;

/// The Qobuz calls the mix needs, implemented by the host.
#[async_trait]
pub trait QobuzTracks: Send + Sync {
    /// `/dynamic/suggest`; empty on failure.
    async fn suggest(
        &self,
        listened_ids: &[u64],
        analysed: &[TrackToAnalyse],
        limit: u32,
    ) -> Vec<Track>;

    async fn track(&self, id: u64) -> Option<Track>;
}

pub struct DailyInputs {
    /// Qobuz ids for the suggest call (recent plays and favorites).
    pub listened_ids: Vec<u64>,
    pub analysed: Vec<TrackToAnalyse>,
    /// Listen log rows, any order.
    pub listens: Vec<ListenRow>,
    /// Display names; matched by `normalize_artist_key`.
    pub blacklisted_artists: Vec<String>,
    /// Unix seconds.
    pub now: i64,
}

pub async fn build_daily<Q: QobuzTracks>(qobuz: &Q, inputs: DailyInputs) -> Vec<Track> {
    let suggestions = qobuz
        .suggest(&inputs.listened_ids, &inputs.analysed, DAILY_COUNT as u32)
        .await;
    let exclusions = exclusions(&inputs);

    let index = Arc::new(CoPlayIndex::build(&inputs.listens));
    let retrievers: Vec<Arc<dyn Retriever>> = vec![
        Arc::new(SuggestList {
            tracks: suggestions.clone(),
        }),
        Arc::new(CoPlayRetriever::new(index)),
    ];
    let engine = Engine::new(
        retrievers,
        Box::new(LinearRanker::default()),
        DiversityParams::default(),
    );
    let request = Request {
        seeds: recent_play_seeds(&inputs.listens),
        count: DAILY_COUNT,
        per_retriever_limit: DAILY_COUNT * 2,
        max_share: BTreeMap::from([(Signal::CoPlay, FAMILIAR_SHARE)]),
    };
    let resolver = DailyResolver::new(qobuz, &suggestions, &inputs.listens);
    let results = engine.recommend(&request, &exclusions, &resolver).await;
    log::info!(
        "[taste] daily: {} suggestions -> {} engine results",
        suggestions.len(),
        results.len()
    );

    if results.len() < MIN_ENGINE_RESULTS {
        return suggestions
            .into_iter()
            .filter(|track| !exclusions.artist_keys.contains(&track_artist_key(track)))
            .collect();
    }
    results.into_iter().map(|r| r.playable).collect()
}

fn exclusions(inputs: &DailyInputs) -> Exclusions {
    let artist_keys = inputs
        .blacklisted_artists
        .iter()
        .map(|name| normalize_artist_key(name))
        .filter(|key| !key.is_empty())
        .collect();
    let since = inputs.now - RECENT_EXCLUSION_SECS;
    let mut tracks = HashSet::new();
    for row in inputs.listens.iter().filter(|row| row.started_at >= since) {
        if !is_play(row.played_ms, row.duration_ms) {
            continue;
        }
        tracks.insert(name_key(&row.artist, &row.title));
        if let Some(isrc) = row.isrc.as_deref().filter(|i| !i.is_empty()) {
            tracks.insert(CandidateKey::Isrc(isrc.to_ascii_uppercase()));
        }
    }
    Exclusions {
        artist_keys,
        tracks,
    }
}

/// The most recent distinct plays, newest weighted highest.
fn recent_play_seeds(listens: &[ListenRow]) -> Vec<Seed> {
    let mut plays: Vec<&ListenRow> = listens
        .iter()
        .filter(|row| is_play(row.played_ms, row.duration_ms))
        .collect();
    plays.sort_by_key(|row| std::cmp::Reverse((row.started_at, row.id)));
    let mut seen = HashSet::new();
    plays
        .into_iter()
        .filter(|row| seen.insert(name_key(&row.artist, &row.title)))
        .take(COPLAY_SEEDS)
        .enumerate()
        .map(|(position, row)| Seed {
            artist: row.artist.clone(),
            title: Some(row.title.clone()),
            isrc: row.isrc.clone(),
            weight: 1.0 - position as f32 / (2 * COPLAY_SEEDS) as f32,
        })
        .collect()
}

fn track_artist(track: &Track) -> &str {
    track
        .performer
        .as_ref()
        .map(|artist| artist.name.as_str())
        .unwrap_or_default()
}

fn track_artist_key(track: &Track) -> String {
    normalize_artist_key(track_artist(track))
}

fn track_candidate(track: &Track) -> Candidate {
    let candidate = Candidate::new(track_artist(track), track.title.clone());
    match track.isrc.as_deref().filter(|i| !i.is_empty()) {
        Some(isrc) => candidate.with_isrc(isrc),
        None => candidate,
    }
}

/// The Qobuz suggest list as a retriever: list order is the score.
struct SuggestList {
    tracks: Vec<Track>,
}

#[async_trait]
impl Retriever for SuggestList {
    fn signal(&self) -> Signal {
        Signal::ServiceSuggest
    }

    fn name(&self) -> &str {
        "qobuz-suggest"
    }

    async fn retrieve(&self, _: &[Seed], limit: usize) -> Result<Vec<Scored>, RetrieveError> {
        let total = self.tracks.len().max(1) as f32;
        Ok(self
            .tracks
            .iter()
            .take(limit)
            .enumerate()
            .map(|(position, track)| Scored {
                candidate: track_candidate(track),
                score: 1.0 - position as f32 / total,
            })
            .collect())
    }
}

/// Suggested tracks resolve from the list itself. Co-play tracks resolve
/// through the Qobuz id that the listen log recorded for them; tracks only
/// heard from other sources are dropped for now.
struct DailyResolver<'a, Q> {
    qobuz: &'a Q,
    known: HashMap<CandidateKey, Track>,
    qobuz_ids: HashMap<CandidateKey, u64>,
}

impl<'a, Q: QobuzTracks> DailyResolver<'a, Q> {
    fn new(qobuz: &'a Q, suggestions: &[Track], listens: &[ListenRow]) -> Self {
        let mut known = HashMap::new();
        for track in suggestions {
            let candidate = track_candidate(track);
            known.insert(name_key(&candidate.artist, &candidate.title), track.clone());
            known.insert(candidate.key(), track.clone());
        }
        let qobuz_ids = listens
            .iter()
            .filter(|row| carries_qobuz_track_id(&row.source))
            .filter_map(|row| {
                let id = u64::try_from(row.track_id?).ok().filter(|id| *id > 0)?;
                Some((name_key(&row.artist, &row.title), id))
            })
            .collect();
        Self {
            qobuz,
            known,
            qobuz_ids,
        }
    }
}

#[async_trait]
impl<'a, Q: QobuzTracks> Resolver for DailyResolver<'a, Q> {
    type Playable = Track;

    async fn resolve(&self, candidate: &Candidate) -> Option<Track> {
        let by_name = name_key(&candidate.artist, &candidate.title);
        if let Some(track) = self.known.get(&candidate.key()).or_else(|| self.known.get(&by_name)) {
            return Some(track.clone());
        }
        let id = *self.qobuz_ids.get(&by_name)?;
        self.qobuz.track(id).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::listen_log::EndReason;
    use qbz_models::Artist;

    const MIN: i64 = 60;
    const NOW: i64 = 100 * 24 * 60 * MIN;

    fn track(id: u64, artist: &str, title: &str) -> Track {
        Track {
            id,
            title: title.into(),
            performer: Some(Artist {
                name: artist.into(),
                ..Artist::default()
            }),
            ..Track::default()
        }
    }

    struct FakeQobuz {
        suggestions: Vec<Track>,
        catalog: Vec<Track>,
    }

    #[async_trait]
    impl QobuzTracks for FakeQobuz {
        async fn suggest(&self, _: &[u64], _: &[TrackToAnalyse], limit: u32) -> Vec<Track> {
            self.suggestions.iter().take(limit as usize).cloned().collect()
        }

        async fn track(&self, id: u64) -> Option<Track> {
            self.catalog.iter().find(|t| t.id == id).cloned()
        }
    }

    /// A played-through Qobuz listen of track `id` at `minute`.
    fn listen(id: u64, artist: &str, title: &str, minute: i64) -> ListenRow {
        let started_at = minute * MIN;
        ListenRow {
            id: minute,
            app_session_id: "s".into(),
            origin_id: "o".into(),
            source: "qobuz".into(),
            source_item_id: id.to_string(),
            track_id: Some(id as i64),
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
            ended_at: Some(started_at + 180),
            played_ms: 180_000,
            end_position_ms: None,
            end_reason: Some(EndReason::Natural),
            context_kind: String::new(),
            context_id: String::new(),
            bit_depth: None,
            sample_rate: None,
            output_backend: None,
        }
    }

    fn suggestions(count: u64) -> Vec<Track> {
        (0..count)
            .map(|n| track(1_000 + n, &format!("New {n}"), &format!("Fresh {n}")))
            .collect()
    }

    /// Two old sessions (days ago) where seed tracks were followed by
    /// neighbour tracks, plus a recent play of the seed.
    fn history() -> (Vec<ListenRow>, Vec<Track>) {
        let day_ago = NOW / MIN - 3 * 24 * 60;
        let mut listens = Vec::new();
        let mut catalog = Vec::new();
        for n in 0..20u64 {
            let start = day_ago + n as i64 * 4;
            listens.push(listen(1, "Seed", "Seed song", start));
            listens.push(listen(10 + n, &format!("Old {n}"), &format!("Old song {n}"), start + 1));
            catalog.push(track(10 + n, &format!("Old {n}"), &format!("Old song {n}")));
        }
        listens.push(listen(1, "Seed", "Seed song", NOW / MIN - 10));
        (listens, catalog)
    }

    fn inputs(listens: Vec<ListenRow>, blacklisted: &[&str]) -> DailyInputs {
        DailyInputs {
            listened_ids: vec![1],
            analysed: Vec::new(),
            listens,
            blacklisted_artists: blacklisted.iter().map(|s| s.to_string()).collect(),
            now: NOW,
        }
    }

    #[tokio::test]
    async fn familiar_tracks_stay_within_their_share() {
        let (listens, catalog) = history();
        let qobuz = FakeQobuz {
            suggestions: suggestions(60),
            catalog,
        };
        let mix = build_daily(&qobuz, inputs(listens, &[])).await;
        assert_eq!(mix.len(), DAILY_COUNT);
        let familiar = mix.iter().filter(|t| t.title.starts_with("Old")).count();
        assert!(familiar > 0, "co-play contributed nothing");
        assert!(familiar <= (DAILY_COUNT as f32 * FAMILIAR_SHARE) as usize, "{familiar}");
    }

    #[tokio::test]
    async fn recently_played_and_blacklisted_tracks_are_left_out() {
        let (mut listens, catalog) = history();
        let mut fresh = suggestions(60);
        fresh.insert(0, track(1, "Seed", "Seed song"));
        listens.push(listen(1_000, "New 0", "Fresh 0", NOW / MIN - 5));
        let qobuz = FakeQobuz {
            suggestions: fresh,
            catalog,
        };
        let mix = build_daily(&qobuz, inputs(listens, &["NEW 1"])).await;
        let titles: Vec<&str> = mix.iter().map(|t| t.title.as_str()).collect();
        assert!(!titles.contains(&"Seed song"));
        assert!(!titles.contains(&"Fresh 0"));
        assert!(!titles.contains(&"Fresh 1"));
    }

    #[tokio::test]
    async fn a_thin_engine_result_falls_back_to_the_plain_suggestions() {
        let qobuz = FakeQobuz {
            suggestions: suggestions(5),
            catalog: Vec::new(),
        };
        let mix = build_daily(&qobuz, inputs(Vec::new(), &["New 2"])).await;
        let titles: Vec<&str> = mix.iter().map(|t| t.title.as_str()).collect();
        assert_eq!(titles, vec!["Fresh 0", "Fresh 1", "Fresh 3", "Fresh 4"]);
    }
}
