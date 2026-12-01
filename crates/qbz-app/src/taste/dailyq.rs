//! DailyQ and WeeklyQ built by the reco engine.
//!
//! Two sources go into the engine: the Qobuz `/dynamic/suggest` list (new
//! music) and co-play from the listen log (session neighbours of what the
//! user played lately). [`RecoPrefs`] selects the sources and sets the
//! familiar share, artist spread and repeat window. The engine adds
//! blacklist exclusion and the skip penalty.
//!
//! The two mixes differ in their seeds and repeat window (see [`MixKind`]).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use async_trait::async_trait;
use qbz_models::source::carries_qobuz_track_id;
use qbz_models::{Track, TrackToAnalyse};
use qbz_reco_engine::{
    Candidate, CandidateKey, Engine, Exclusions, Ranker, Request, Resolver, RetrieveError,
    Retriever, Scored, Seed, Signal,
};
use qbz_text_utils::artist_key::normalize_artist_key;

use super::coplay::{name_key, CoPlayIndex, CoPlayRetriever};
use super::impressions::Impression;
use super::prefs::RecoPrefs;
use crate::listen_log::{is_play, ListenRow};

pub const MIX_COUNT: usize = 50;
/// The window WeeklyQ seeds from, and its shortest repeat window.
pub const WEEK_SECS: i64 = 7 * 24 * 60 * 60;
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

pub struct MixInputs {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixKind {
    /// Seeds: the most recent distinct plays.
    Daily,
    /// Seeds: the most played tracks of the last 7 days. Tracks played in
    /// the last 7 days are left out unless the repeat window is Off.
    Weekly,
}

impl MixKind {
    fn repeat_window_secs(self, prefs: &RecoPrefs) -> i64 {
        let chosen = prefs.repeat_window.seconds();
        match self {
            MixKind::Weekly if chosen > 0 => chosen.max(WEEK_SECS),
            _ => chosen,
        }
    }

    fn seeds(self, listens: &[ListenRow], now: i64) -> Vec<Seed> {
        match self {
            MixKind::Daily => recent_play_seeds(listens),
            MixKind::Weekly => weekly_top_seeds(listens, now - WEEK_SECS),
        }
    }
}

/// The mix plus what the engine showed, for learning
/// ([`super::impressions`]). The plain-suggestions fallback shows no
/// impressions: no ranking was made.
pub struct MixResult {
    pub tracks: Vec<Track>,
    pub impressions: Vec<Impression>,
}

/// `ranker` is usually a `BlendedRanker` fitted on past impressions.
pub async fn build_mix<Q: QobuzTracks>(
    qobuz: &Q,
    inputs: MixInputs,
    prefs: &RecoPrefs,
    kind: MixKind,
    ranker: Box<dyn Ranker>,
) -> MixResult {
    let prefs = prefs.clone().normalized();
    let suggestions = if prefs.use_qobuz_suggestions {
        qobuz
            .suggest(&inputs.listened_ids, &inputs.analysed, MIX_COUNT as u32)
            .await
    } else {
        Vec::new()
    };
    let exclusions = exclusions(&inputs, kind.repeat_window_secs(&prefs));

    let mut retrievers: Vec<Arc<dyn Retriever>> = Vec::new();
    if prefs.use_qobuz_suggestions {
        retrievers.push(Arc::new(SuggestList {
            tracks: suggestions.clone(),
        }));
    }
    if prefs.use_listening_sessions {
        let index = Arc::new(CoPlayIndex::build(&inputs.listens));
        retrievers.push(Arc::new(CoPlayRetriever::new(index)));
    }
    let engine = Engine::new(retrievers, ranker, prefs.diversity());
    let request = Request {
        seeds: kind.seeds(&inputs.listens, inputs.now),
        count: MIX_COUNT,
        per_retriever_limit: MIX_COUNT * 2,
        max_share: prefs.max_share(),
    };
    let resolver = DailyResolver::new(qobuz, &suggestions, &inputs.listens);
    let results = engine.recommend(&request, &exclusions, &resolver).await;
    log::info!(
        "[taste] {kind:?}: {} suggestions -> {} engine results",
        suggestions.len(),
        results.len()
    );

    if results.len() < MIN_ENGINE_RESULTS && prefs.use_qobuz_suggestions {
        let tracks = suggestions
            .into_iter()
            .filter(|track| !exclusions.artist_keys.contains(&track_artist_key(track)))
            .collect();
        return MixResult {
            tracks,
            impressions: Vec::new(),
        };
    }
    let impressions = results
        .iter()
        .map(|r| Impression {
            artist: r.candidate.artist.clone(),
            title: r.candidate.title.clone(),
            signals: r.candidate.signals.clone(),
        })
        .collect();
    MixResult {
        tracks: results.into_iter().map(|r| r.playable).collect(),
        impressions,
    }
}

/// `repeat_window_secs == 0` excludes no tracks.
fn exclusions(inputs: &MixInputs, repeat_window_secs: i64) -> Exclusions {
    let artist_keys = inputs
        .blacklisted_artists
        .iter()
        .map(|name| normalize_artist_key(name))
        .filter(|key| !key.is_empty())
        .collect();
    let mut tracks = HashSet::new();
    let since = inputs.now - repeat_window_secs;
    let recent = inputs
        .listens
        .iter()
        .filter(|row| repeat_window_secs > 0 && row.started_at >= since);
    for row in recent {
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

/// The most played distinct tracks since `since`, weighted by play count.
fn weekly_top_seeds(listens: &[ListenRow], since: i64) -> Vec<Seed> {
    let mut counts: HashMap<CandidateKey, (u32, &ListenRow)> = HashMap::new();
    for row in listens {
        if row.started_at < since || !is_play(row.played_ms, row.duration_ms) {
            continue;
        }
        let entry = counts
            .entry(name_key(&row.artist, &row.title))
            .or_insert((0, row));
        entry.0 += 1;
    }
    let mut ranked: Vec<(u32, &ListenRow)> = counts.into_values().collect();
    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.started_at.cmp(&a.1.started_at))
            .then_with(|| a.1.id.cmp(&b.1.id))
    });
    let top = ranked.first().map(|(count, _)| *count).unwrap_or(1) as f32;
    ranked
        .into_iter()
        .take(COPLAY_SEEDS)
        .map(|(count, row)| Seed {
            artist: row.artist.clone(),
            title: Some(row.title.clone()),
            isrc: row.isrc.clone(),
            weight: count as f32 / top,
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

    fn prior() -> Box<dyn Ranker> {
        Box::new(qbz_reco_engine::LinearRanker::default())
    }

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

    fn inputs(listens: Vec<ListenRow>, blacklisted: &[&str]) -> MixInputs {
        MixInputs {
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
        let prefs = RecoPrefs::default();
        let mix = build_mix(&qobuz, inputs(listens, &[]), &prefs, MixKind::Daily, prior()).await.tracks;
        assert_eq!(mix.len(), MIX_COUNT);
        let familiar = mix.iter().filter(|t| t.title.starts_with("Old")).count();
        assert!(familiar > 0, "co-play contributed nothing");
        let cap = MIX_COUNT * usize::from(prefs.familiar_percent) / 100;
        assert!(familiar <= cap, "{familiar}");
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
        let mix = build_mix(&qobuz, inputs(listens, &["NEW 1"]), &RecoPrefs::default(), MixKind::Daily, prior()).await.tracks;
        let titles: Vec<&str> = mix.iter().map(|t| t.title.as_str()).collect();
        assert!(!titles.contains(&"Seed song"));
        assert!(!titles.contains(&"Fresh 0"));
        assert!(!titles.contains(&"Fresh 1"));
    }

    #[tokio::test]
    async fn zero_familiar_share_gives_only_new_tracks() {
        let (listens, catalog) = history();
        let qobuz = FakeQobuz {
            suggestions: suggestions(60),
            catalog,
        };
        let prefs = RecoPrefs {
            familiar_percent: 0,
            ..RecoPrefs::default()
        };
        let mix = build_mix(&qobuz, inputs(listens, &[]), &prefs, MixKind::Daily, prior()).await.tracks;
        assert!(mix.iter().all(|t| t.title.starts_with("Fresh")));
    }

    #[tokio::test]
    async fn sessions_only_never_asks_qobuz_for_suggestions() {
        let (listens, catalog) = history();
        let qobuz = FakeQobuz {
            suggestions: suggestions(60),
            catalog,
        };
        let prefs = RecoPrefs {
            use_qobuz_suggestions: false,
            ..RecoPrefs::default()
        };
        let mix = build_mix(&qobuz, inputs(listens, &[]), &prefs, MixKind::Daily, prior()).await.tracks;
        assert!(!mix.is_empty());
        assert!(mix.iter().all(|t| t.title.starts_with("Old")));
    }

    #[tokio::test]
    async fn repeat_window_off_keeps_recently_played_tracks() {
        let (listens, catalog) = history();
        let mut fresh = suggestions(60);
        fresh.insert(0, track(1, "Seed", "Seed song"));
        let qobuz = FakeQobuz {
            suggestions: fresh,
            catalog,
        };
        let prefs = RecoPrefs {
            repeat_window: super::super::prefs::RepeatWindow::Off,
            ..RecoPrefs::default()
        };
        let mix = build_mix(&qobuz, inputs(listens, &[]), &prefs, MixKind::Daily, prior()).await.tracks;
        assert!(mix.iter().any(|t| t.title == "Seed song"));
    }

    #[test]
    fn weekly_repeat_window_is_at_least_a_week_unless_off() {
        let day = RecoPrefs::default();
        assert_eq!(MixKind::Weekly.repeat_window_secs(&day), WEEK_SECS);
        assert_eq!(MixKind::Daily.repeat_window_secs(&day), 24 * 60 * 60);
        let month = RecoPrefs {
            repeat_window: super::super::prefs::RepeatWindow::Month,
            ..RecoPrefs::default()
        };
        assert_eq!(MixKind::Weekly.repeat_window_secs(&month), 30 * 24 * 60 * 60);
        let off = RecoPrefs {
            repeat_window: super::super::prefs::RepeatWindow::Off,
            ..RecoPrefs::default()
        };
        assert_eq!(MixKind::Weekly.repeat_window_secs(&off), 0);
    }

    #[test]
    fn weekly_seeds_rank_by_play_count_within_the_week() {
        let now_min = NOW / MIN;
        let listens = vec![
            listen(1, "A", "once", now_min - 100),
            listen(2, "B", "twice", now_min - 90),
            listen(2, "B", "twice", now_min - 80),
            listen(3, "C", "old favourite", now_min - 8 * 24 * 60),
            listen(3, "C", "old favourite", now_min - 8 * 24 * 60 + 5),
            listen(3, "C", "old favourite", now_min - 8 * 24 * 60 + 10),
        ];
        let seeds = MixKind::Weekly.seeds(&listens, NOW);
        let titles: Vec<&str> = seeds.iter().filter_map(|s| s.title.as_deref()).collect();
        assert_eq!(titles, vec!["twice", "once"]);
        assert_eq!(seeds[0].weight, 1.0);
        assert_eq!(seeds[1].weight, 0.5);
    }

    #[tokio::test]
    async fn weekly_leaves_out_tracks_played_this_week() {
        let (mut listens, catalog) = history();
        let mut fresh = suggestions(60);
        fresh.insert(0, track(2_000, "Week", "played on monday"));
        listens.push(listen(2_000, "Week", "played on monday", NOW / MIN - 3 * 24 * 60));
        let qobuz = FakeQobuz {
            suggestions: fresh,
            catalog,
        };
        let daily = build_mix(&qobuz, inputs(listens.clone(), &[]), &RecoPrefs::default(), MixKind::Daily, prior()).await.tracks;
        let weekly = build_mix(&qobuz, inputs(listens, &[]), &RecoPrefs::default(), MixKind::Weekly, prior()).await.tracks;
        assert!(daily.iter().any(|t| t.title == "played on monday"));
        assert!(!weekly.iter().any(|t| t.title == "played on monday"));
    }

    #[tokio::test]
    async fn engine_results_come_with_their_impressions() {
        let (listens, catalog) = history();
        let qobuz = FakeQobuz {
            suggestions: suggestions(60),
            catalog,
        };
        let result = build_mix(&qobuz, inputs(listens, &[]), &RecoPrefs::default(), MixKind::Daily, prior()).await;
        assert_eq!(result.impressions.len(), result.tracks.len());
        let familiar = result.impressions.iter().find(|i| i.title.starts_with("Old")).unwrap();
        assert!(familiar.signals.contains_key(&Signal::CoPlay));
    }

    #[tokio::test]
    async fn a_thin_engine_result_falls_back_to_the_plain_suggestions() {
        let qobuz = FakeQobuz {
            suggestions: suggestions(5),
            catalog: Vec::new(),
        };
        let mix = build_mix(&qobuz, inputs(Vec::new(), &["New 2"]), &RecoPrefs::default(), MixKind::Daily, prior()).await.tracks;
        let titles: Vec<&str> = mix.iter().map(|t| t.title.as_str()).collect();
        assert_eq!(titles, vec!["Fresh 0", "Fresh 1", "Fresh 3", "Fresh 4"]);
    }
}
