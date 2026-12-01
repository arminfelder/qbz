//! Seeds for infinite play: which artists the next radio should start from.
//!
//! The finished queue can end on a local, Plex or Jellyfin track, whose id
//! is not a Qobuz id. Seeds therefore carry the artist name, plus a Qobuz
//! track id only when the row really has one.

use qbz_models::source::carries_qobuz_track_id;
use qbz_models::QueueTrack;
use qbz_text_utils::artist_key::normalize_artist_key;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeedArtist {
    pub name: String,
    /// A Qobuz track by this artist, when the queue row is a Qobuz row.
    pub qobuz_track_id: Option<u64>,
}

/// Up to `max` distinct artists from `recent_first` (most recent track
/// first). Rows without an artist name are skipped.
pub fn seed_artists(recent_first: &[QueueTrack], max: usize) -> Vec<SeedArtist> {
    let mut seen = std::collections::HashSet::new();
    recent_first
        .iter()
        .filter(|track| seen.insert(normalize_artist_key(&track.artist)) && !track.artist.trim().is_empty())
        .take(max)
        .map(|track| SeedArtist {
            name: track.artist.trim().to_string(),
            qobuz_track_id: has_qobuz_id(track).then_some(track.id),
        })
        .collect()
}

fn has_qobuz_id(track: &QueueTrack) -> bool {
    !track.is_local && track.id > 0 && carries_qobuz_track_id(track.source.as_deref().unwrap_or(""))
}

/// The Qobuz artist whose name equals `name` after folding case, accents
/// and punctuation. A near miss is not a match: a wrong artist would start
/// an unrelated radio.
pub fn match_artist(name: &str, candidates: &[(u64, String)]) -> Option<u64> {
    let wanted = normalize_artist_key(name);
    if wanted.is_empty() {
        return None;
    }
    candidates
        .iter()
        .find(|(_, candidate)| normalize_artist_key(candidate) == wanted)
        .map(|(id, _)| *id)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(id: u64, artist: &str, source: Option<&str>, is_local: bool) -> QueueTrack {
        QueueTrack {
            id,
            title: format!("T{id}"),
            version: None,
            artist: artist.into(),
            album: "LP".into(),
            album_version: None,
            duration_secs: 200,
            artwork_url: None,
            hires: false,
            bit_depth: None,
            sample_rate: None,
            is_local,
            album_id: None,
            artist_id: None,
            streamable: true,
            source: source.map(String::from),
            parental_warning: false,
            source_item_id_hint: None,
            context_kind: None,
            context_id: None,
            isrc: None,
            recording_mbid: None,
        }
    }

    #[test]
    fn local_and_media_server_rows_give_names_without_qobuz_ids() {
        let recent = vec![
            row(7, "Local Band", Some("local"), true),
            row(1 << 41, "Jelly Band", Some("jellyfin"), true),
            row(42, "Qobuz Band", Some("qobuz"), false),
        ];
        let seeds = seed_artists(&recent, 3);
        assert_eq!(seeds[0], SeedArtist { name: "Local Band".into(), qobuz_track_id: None });
        assert_eq!(seeds[1].qobuz_track_id, None);
        assert_eq!(seeds[2].qobuz_track_id, Some(42));
    }

    #[test]
    fn seeds_are_distinct_artists_in_recency_order_and_capped() {
        let recent = vec![
            row(1, "A", Some("qobuz"), false),
            row(2, "a", Some("qobuz"), false),
            row(3, "B", None, false),
            row(4, "  ", None, false),
            row(5, "C", None, false),
            row(6, "D", None, false),
        ];
        let names: Vec<String> = seed_artists(&recent, 3).into_iter().map(|s| s.name).collect();
        assert_eq!(names, vec!["A", "B", "C"]);
    }

    #[test]
    fn a_missing_source_on_a_streamed_row_still_counts_as_qobuz() {
        let seeds = seed_artists(&[row(9, "A", None, false)], 1);
        assert_eq!(seeds[0].qobuz_track_id, Some(9));
    }

    #[test]
    fn artist_match_folds_spelling_but_rejects_near_misses() {
        let candidates = vec![(1, "Beyoncé Tribute".to_string()), (2, "BEYONCE".to_string())];
        assert_eq!(match_artist("Beyoncé", &candidates), Some(2));
        assert_eq!(match_artist("Nobody", &candidates), None);
        assert_eq!(match_artist(" - ", &candidates), None);
    }
}
