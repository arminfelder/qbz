//! Decayed per-artist and per-track scores from listens and explicit signals.

use std::collections::HashMap;

use qbz_models::source::carries_qobuz_track_id;

use super::keys::{ArtistKey, TrackKey};
use crate::listen_log::{is_play, is_skip, ListenRow};

const SECONDS_PER_DAY: f64 = 86_400.0;

/// Defaults are the constants of the former `reco_store` scorer.
#[derive(Debug, Clone, PartialEq)]
pub struct TasteParams {
    /// Inputs older than this are ignored.
    pub lookback_days: u32,
    /// The weight of an input halves after this many days.
    pub half_life_days: f64,
    pub play_weight: f64,
    /// Negative: a skip lowers the score.
    pub skip_weight: f64,
    pub favorite_weight: f64,
    pub playlist_add_weight: f64,
}

impl Default for TasteParams {
    fn default() -> Self {
        Self {
            lookback_days: 90,
            half_life_days: 21.0,
            play_weight: 1.0,
            skip_weight: -0.5,
            favorite_weight: 3.0,
            playlist_add_weight: 1.2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignalKind {
    Favorite,
    PlaylistAdd,
}

/// An explicit like that is not a listen: a favorite or a playlist add.
#[derive(Debug, Clone, PartialEq)]
pub struct TasteSignal {
    pub kind: SignalKind,
    pub artist: String,
    /// Set only when the id is known to be a Qobuz artist id.
    pub artist_qobuz_id: Option<u64>,
    pub track: Option<TrackKey>,
    /// Unix seconds.
    pub at: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ArtistTaste {
    pub key: ArtistKey,
    /// The most recent spelling seen.
    pub name: String,
    pub qobuz_id: Option<u64>,
    /// Decayed sum of all weights. Can be negative.
    pub score: f64,
    pub plays: u32,
    pub skips: u32,
    /// Unix seconds of the newest input.
    pub last_at: i64,
}

#[derive(Debug, Clone, Default)]
pub struct TasteProfile {
    /// Sorted by score, highest first.
    artists: Vec<ArtistTaste>,
    artist_index: HashMap<ArtistKey, usize>,
    tracks: HashMap<TrackKey, f64>,
}

impl TasteProfile {
    /// `now` is unix seconds. Inputs in the future count as age zero.
    pub fn build(
        now: i64,
        params: &TasteParams,
        listens: &[ListenRow],
        signals: &[TasteSignal],
    ) -> Self {
        let mut builder = Builder::new(now, params);
        for row in listens {
            builder.add_listen(row);
        }
        for signal in signals {
            builder.add_signal(signal);
        }
        builder.finish()
    }

    pub fn is_empty(&self) -> bool {
        self.artists.is_empty()
    }

    /// Artists with a positive score, highest first.
    pub fn top_artists(&self, count: usize) -> impl Iterator<Item = &ArtistTaste> {
        self.artists
            .iter()
            .filter(|artist| artist.score > 0.0)
            .take(count)
    }

    pub fn artist(&self, name: &str) -> Option<&ArtistTaste> {
        let key = ArtistKey::from_name(name)?;
        let index = self.artist_index.get(&key)?;
        Some(&self.artists[*index])
    }

    /// The Qobuz artist id for a name from any source, when one was seen.
    pub fn artist_alias(&self, name: &str) -> Option<u64> {
        self.artist(name)?.qobuz_id
    }

    /// Decayed score of one track, 0.0 when it was never seen.
    pub fn track_score(&self, key: &TrackKey) -> f64 {
        self.tracks.get(key).copied().unwrap_or(0.0)
    }
}

struct ArtistAccumulator {
    name: String,
    score: f64,
    plays: u32,
    skips: u32,
    last_at: i64,
    qobuz_id_votes: HashMap<u64, u32>,
}

struct Builder<'a> {
    now: i64,
    oldest: i64,
    params: &'a TasteParams,
    artists: HashMap<ArtistKey, ArtistAccumulator>,
    tracks: HashMap<TrackKey, f64>,
}

impl<'a> Builder<'a> {
    fn new(now: i64, params: &'a TasteParams) -> Self {
        let lookback_secs = i64::from(params.lookback_days) * 86_400;
        Self {
            now,
            oldest: now.saturating_sub(lookback_secs),
            params,
            artists: HashMap::new(),
            tracks: HashMap::new(),
        }
    }

    fn add_listen(&mut self, row: &ListenRow) {
        if row.started_at < self.oldest {
            return;
        }
        let weight = self.listen_weight(row);
        if weight == 0.0 {
            return;
        }
        let decayed = weight * self.decay(row.started_at);
        *self.tracks.entry(TrackKey::from_listen(row)).or_insert(0.0) += decayed;

        let Some(artist) = self.artist_entry(&row.artist, row.started_at) else {
            return;
        };
        artist.score += decayed;
        if weight > 0.0 {
            artist.plays += 1;
        } else {
            artist.skips += 1;
        }
        if let Some(id) = qobuz_artist_id(row) {
            *artist.qobuz_id_votes.entry(id).or_insert(0) += 1;
        }
    }

    fn add_signal(&mut self, signal: &TasteSignal) {
        if signal.at < self.oldest {
            return;
        }
        let weight = match signal.kind {
            SignalKind::Favorite => self.params.favorite_weight,
            SignalKind::PlaylistAdd => self.params.playlist_add_weight,
        };
        let decayed = weight * self.decay(signal.at);
        if let Some(track) = &signal.track {
            *self.tracks.entry(track.clone()).or_insert(0.0) += decayed;
        }
        let Some(artist) = self.artist_entry(&signal.artist, signal.at) else {
            return;
        };
        artist.score += decayed;
        if let Some(id) = signal.artist_qobuz_id {
            *artist.qobuz_id_votes.entry(id).or_insert(0) += 1;
        }
    }

    /// Play weight, skip weight, or 0.0 for a listen that is neither.
    fn listen_weight(&self, row: &ListenRow) -> f64 {
        if is_play(row.played_ms, row.duration_ms) {
            return self.params.play_weight;
        }
        if is_skip(row.end_reason, row.played_ms, row.duration_ms) {
            return self.params.skip_weight;
        }
        0.0
    }

    fn decay(&self, at: i64) -> f64 {
        if self.params.half_life_days <= 0.0 {
            return 1.0;
        }
        let age_days = self.now.saturating_sub(at).max(0) as f64 / SECONDS_PER_DAY;
        0.5_f64.powf(age_days / self.params.half_life_days)
    }

    fn artist_entry(&mut self, name: &str, at: i64) -> Option<&mut ArtistAccumulator> {
        let key = ArtistKey::from_name(name)?;
        let entry = self.artists.entry(key).or_insert_with(|| ArtistAccumulator {
            name: name.trim().to_string(),
            score: 0.0,
            plays: 0,
            skips: 0,
            last_at: at,
            qobuz_id_votes: HashMap::new(),
        });
        if at >= entry.last_at {
            entry.last_at = at;
            entry.name = name.trim().to_string();
        }
        Some(entry)
    }

    fn finish(self) -> TasteProfile {
        let mut artists: Vec<ArtistTaste> = self
            .artists
            .into_iter()
            .map(|(key, acc)| ArtistTaste {
                key,
                qobuz_id: most_voted(&acc.qobuz_id_votes),
                name: acc.name,
                score: acc.score,
                plays: acc.plays,
                skips: acc.skips,
                last_at: acc.last_at,
            })
            .collect();
        artists.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.key.cmp(&b.key)));
        let artist_index = artists
            .iter()
            .enumerate()
            .map(|(index, artist)| (artist.key.clone(), index))
            .collect();
        TasteProfile {
            artists,
            artist_index,
            tracks: self.tracks,
        }
    }
}

/// The listen log stores the queue's `artist_id`. It is a Qobuz artist id
/// only for rows whose source carries Qobuz ids.
fn qobuz_artist_id(row: &ListenRow) -> Option<u64> {
    if !carries_qobuz_track_id(&row.source) {
        return None;
    }
    row.artist_id.as_deref()?.trim().parse().ok()
}

/// Highest vote count wins; a tie goes to the smaller id, so the result is
/// stable across runs.
fn most_voted(votes: &HashMap<u64, u32>) -> Option<u64> {
    votes
        .iter()
        .max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)))
        .map(|(id, _)| *id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::listen_log::EndReason;

    const NOW: i64 = 1_000_000_000;
    const DAY: i64 = 86_400;

    fn listen(artist: &str, source: &str, started_at: i64, reason: EndReason, played_ms: u64) -> ListenRow {
        ListenRow {
            id: 0,
            app_session_id: "s".into(),
            origin_id: "o".into(),
            source: source.into(),
            source_item_id: format!("{artist}-item"),
            track_id: None,
            album_id: None,
            artist_id: None,
            isrc: None,
            recording_mbid: None,
            title: "Song".into(),
            artist: artist.into(),
            album: None,
            album_artist: None,
            artwork_key: None,
            duration_ms: 200_000,
            started_at,
            ended_at: None,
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

    fn play(artist: &str, source: &str, started_at: i64) -> ListenRow {
        listen(artist, source, started_at, EndReason::Natural, 200_000)
    }

    fn skip(artist: &str, started_at: i64) -> ListenRow {
        listen(artist, "qobuz", started_at, EndReason::Skip, 5_000)
    }

    fn build(listens: &[ListenRow], signals: &[TasteSignal]) -> TasteProfile {
        TasteProfile::build(NOW, &TasteParams::default(), listens, signals)
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn a_play_one_half_life_ago_counts_half() {
        let profile = build(&[play("Band", "qobuz", NOW - 21 * DAY)], &[]);
        assert!(close(profile.artist("Band").unwrap().score, 0.5));
    }

    #[test]
    fn inputs_outside_the_lookback_are_ignored() {
        let profile = build(&[play("Band", "qobuz", NOW - 91 * DAY)], &[]);
        assert!(profile.is_empty());
    }

    #[test]
    fn skips_lower_the_score_and_short_partial_listens_count_nothing() {
        let partial = listen("Band", "qobuz", NOW, EndReason::Stop, 5_000);
        let profile = build(&[play("Band", "qobuz", NOW), skip("Band", NOW), partial], &[]);
        let band = profile.artist("Band").unwrap();
        assert!(close(band.score, 0.5));
        assert_eq!((band.plays, band.skips), (1, 1));
    }

    #[test]
    fn a_net_negative_artist_is_not_a_top_artist() {
        let profile = build(&[skip("Band", NOW), skip("Band", NOW)], &[]);
        assert_eq!(profile.top_artists(10).count(), 0);
        assert!(profile.artist("Band").unwrap().score < 0.0);
    }

    #[test]
    fn favorites_and_playlist_adds_use_their_weights() {
        let signals = [
            TasteSignal {
                kind: SignalKind::Favorite,
                artist: "Band".into(),
                artist_qobuz_id: None,
                track: None,
                at: NOW,
            },
            TasteSignal {
                kind: SignalKind::PlaylistAdd,
                artist: "Other".into(),
                artist_qobuz_id: None,
                track: None,
                at: NOW,
            },
        ];
        let profile = build(&[], &signals);
        assert!(close(profile.artist("Band").unwrap().score, 3.0));
        assert!(close(profile.artist("Other").unwrap().score, 1.2));
        let order: Vec<&str> = profile.top_artists(2).map(|a| a.name.as_str()).collect();
        assert_eq!(order, vec!["Band", "Other"]);
    }

    #[test]
    fn sources_merge_by_artist_name_and_the_alias_comes_from_qobuz_rows() {
        let mut qobuz = play("Beyoncé", "qobuz", NOW - DAY);
        qobuz.artist_id = Some("123".into());
        let local = play("BEYONCE", "local", NOW);
        let profile = build(&[qobuz, local], &[]);
        let artist = profile.artist("beyonce").unwrap();
        assert_eq!(artist.plays, 2);
        assert_eq!(artist.name, "BEYONCE");
        assert_eq!(profile.artist_alias("Beyonce"), Some(123));
    }

    #[test]
    fn media_server_artist_ids_never_become_qobuz_aliases() {
        let mut jellyfin = play("Band", "jellyfin", NOW);
        jellyfin.artist_id = Some((1u64 << 41).to_string());
        let profile = build(&[jellyfin], &[]);
        assert_eq!(profile.artist_alias("Band"), None);
    }

    #[test]
    fn track_scores_merge_on_isrc_across_sources() {
        let mut qobuz = play("Band", "qobuz", NOW);
        qobuz.isrc = Some("usrc17607839".into());
        let mut local = play("Band", "local", NOW);
        local.isrc = Some("USRC17607839".into());
        let profile = build(&[qobuz, local], &[]);
        let key = TrackKey::Isrc("USRC17607839".into());
        assert!(close(profile.track_score(&key), 2.0));
    }

    #[test]
    fn nameless_artists_are_skipped_but_their_track_still_counts() {
        let profile = build(&[play(" - ", "local", NOW)], &[]);
        assert!(profile.is_empty());
        let key = TrackKey::Source {
            source: "local".into(),
            item_id: " - -item".into(),
        };
        assert!(close(profile.track_score(&key), 1.0));
    }
}
