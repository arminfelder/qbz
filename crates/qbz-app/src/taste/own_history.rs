//! The user's in-app listening as plain sets, for recommenders that should
//! not suggest what the user already plays.

use std::collections::{HashMap, HashSet};

use qbz_models::source::carries_qobuz_track_id;

use super::profile::{TasteParams, TasteProfile};
use crate::listen_log::{is_play, ListenRow};

/// An artist counts as known after this many plays.
pub const KNOWN_ARTIST_MIN_PLAYS: u32 = 2;
const TOP_ARTISTS: usize = 6;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct OwnHistory {
    /// Qobuz album ids of played albums.
    pub played_album_ids: HashSet<String>,
    /// Qobuz track ids of played tracks.
    pub played_track_ids: HashSet<u64>,
    /// Qobuz artist ids played at least [`KNOWN_ARTIST_MIN_PLAYS`] times.
    pub known_artist_ids: HashSet<u64>,
    /// Most played artist names, best first.
    pub top_artist_names: Vec<String>,
}

pub fn own_history(listens: &[ListenRow], now: i64) -> OwnHistory {
    let mut history = OwnHistory::default();
    let mut artist_plays: HashMap<u64, u32> = HashMap::new();
    for row in listens {
        if !is_play(row.played_ms, row.duration_ms) || !carries_qobuz_track_id(&row.source) {
            continue;
        }
        if let Some(album) = row.album_id.as_deref().filter(|id| !id.is_empty()) {
            history.played_album_ids.insert(album.to_string());
        }
        if let Some(track) = row.track_id.and_then(|id| u64::try_from(id).ok()).filter(|id| *id > 0) {
            history.played_track_ids.insert(track);
        }
        if let Some(artist) = row.artist_id.as_deref().and_then(|id| id.trim().parse::<u64>().ok()) {
            *artist_plays.entry(artist).or_insert(0) += 1;
        }
    }
    history.known_artist_ids = artist_plays
        .into_iter()
        .filter(|(_, plays)| *plays >= KNOWN_ARTIST_MIN_PLAYS)
        .map(|(id, _)| id)
        .collect();
    let profile = TasteProfile::build(now, &TasteParams::default(), listens, &[]);
    history.top_artist_names = profile
        .top_artists(TOP_ARTISTS)
        .map(|artist| artist.name.clone())
        .collect();
    history
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::listen_log::EndReason;

    const NOW: i64 = 1_000_000_000;

    fn row(source: &str, artist: &str, artist_id: &str, album_id: &str, track_id: i64, played: bool) -> ListenRow {
        ListenRow {
            id: track_id,
            app_session_id: "s".into(),
            origin_id: "o".into(),
            source: source.into(),
            source_item_id: track_id.to_string(),
            track_id: Some(track_id),
            album_id: Some(album_id.into()),
            artist_id: Some(artist_id.into()),
            isrc: None,
            recording_mbid: None,
            title: "T".into(),
            artist: artist.into(),
            album: Some("LP".into()),
            album_artist: None,
            artwork_key: None,
            duration_ms: 200_000,
            started_at: NOW - 60,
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
    fn qobuz_plays_fill_the_sets_and_other_sources_do_not() {
        let listens = vec![
            row("qobuz", "A", "10", "alb-1", 1, true),
            row("qobuz", "A", "10", "alb-2", 2, true),
            row("qobuz", "B", "20", "alb-3", 3, true),
            row("qobuz", "C", "30", "alb-4", 4, false),
            row("jellyfin", "D", "2199023255552", "jf-album", 2_199_023_255_553, true),
        ];
        let own = own_history(&listens, NOW);
        assert_eq!(own.played_album_ids, ["alb-1", "alb-2", "alb-3"].iter().map(|s| s.to_string()).collect());
        assert_eq!(own.played_track_ids, [1, 2, 3].into_iter().collect());
        assert_eq!(own.known_artist_ids, [10].into_iter().collect(), "known needs two plays");
        assert_eq!(own.top_artist_names.first().map(String::as_str), Some("A"));
    }

    #[test]
    fn no_history_gives_empty_sets() {
        assert_eq!(own_history(&[], NOW), OwnHistory::default());
    }
}
