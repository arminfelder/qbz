//! Home rails from the user's own listening: which favourites lead, which
//! forgotten favourites to bring back, and which album seeds "Similar to".
//!
//! Every function keeps its input usable when there is no history (history
//! off, a new user): the order then stays as given.

use std::collections::HashMap;

use qbz_models::source::carries_qobuz_track_id;

use super::profile::TasteProfile;
use crate::listen_log::{is_play, ListenRow};

const DAY_SECS: i64 = 24 * 60 * 60;
/// An album played within this window is not "forgotten".
pub const REDISCOVER_QUIET_SECS: i64 = 30 * DAY_SECS;
/// "Similar to" seeds from the most played album of this window.
pub const SEED_WINDOW_SECS: i64 = 14 * DAY_SECS;

/// Items by taste score of their artist, best first. Items whose artist has
/// no positive score keep their relative order after the scored ones.
pub fn rank_by_artist_taste<T>(items: Vec<T>, artist: impl Fn(&T) -> &str, profile: &TasteProfile) -> Vec<T> {
    let mut scored: Vec<(f64, usize, T)> = items
        .into_iter()
        .enumerate()
        .map(|(index, item)| {
            let score = profile
                .artist(artist(&item))
                .map(|taste| taste.score)
                .filter(|score| *score > 0.0)
                .unwrap_or(0.0);
            (score, index, item)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    scored.into_iter().map(|(_, _, item)| item).collect()
}

/// Favourite albums worth bringing back: none played in the last
/// [`REDISCOVER_QUIET_SECS`]. Albums the user played a lot earlier come
/// first, then never-played ones in their given order.
pub fn rediscover_order<T>(albums: Vec<T>, album_id: impl Fn(&T) -> &str, listens: &[ListenRow], now: i64) -> Vec<T> {
    let quiet_since = now - REDISCOVER_QUIET_SECS;
    let mut recent: HashMap<&str, u32> = HashMap::new();
    let mut earlier: HashMap<&str, u32> = HashMap::new();
    for row in listens {
        let Some(id) = qobuz_album_id(row) else {
            continue;
        };
        if !is_play(row.played_ms, row.duration_ms) {
            continue;
        }
        let bucket = if row.started_at >= quiet_since { &mut recent } else { &mut earlier };
        *bucket.entry(id).or_insert(0) += 1;
    }
    let mut kept: Vec<(u32, usize, T)> = albums
        .into_iter()
        .enumerate()
        .filter(|(_, album)| !recent.contains_key(album_id(album)))
        .map(|(index, album)| (earlier.get(album_id(&album)).copied().unwrap_or(0), index, album))
        .collect();
    kept.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    kept.into_iter().map(|(_, _, album)| album).collect()
}

/// The most played Qobuz album of the last [`SEED_WINDOW_SECS`] as
/// `(album_id, title)`; ties go to the most recently played.
pub fn similar_seed(listens: &[ListenRow], now: i64) -> Option<(String, String)> {
    let since = now - SEED_WINDOW_SECS;
    let mut plays: HashMap<&str, (u32, i64, &str)> = HashMap::new();
    for row in listens.iter().filter(|row| row.started_at >= since) {
        let Some(id) = qobuz_album_id(row) else {
            continue;
        };
        if !is_play(row.played_ms, row.duration_ms) {
            continue;
        }
        let title = row.album.as_deref().unwrap_or("");
        let entry = plays.entry(id).or_insert((0, row.started_at, title));
        entry.0 += 1;
        if row.started_at >= entry.1 {
            entry.1 = row.started_at;
            entry.2 = title;
        }
    }
    plays
        .into_iter()
        .max_by(|a, b| a.1 .0.cmp(&b.1 .0).then(a.1 .1.cmp(&b.1 .1)).then(b.0.cmp(a.0)))
        .map(|(id, (_, _, title))| (id.to_string(), title.to_string()))
}

/// Album id of a row that came from Qobuz; other sources use other ids.
fn qobuz_album_id(row: &ListenRow) -> Option<&str> {
    if !carries_qobuz_track_id(&row.source) {
        return None;
    }
    row.album_id.as_deref().filter(|id| !id.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::listen_log::EndReason;
    use crate::taste::profile::TasteParams;

    const NOW: i64 = 1_000_000_000;

    fn play(artist: &str, album_id: &str, album: &str, source: &str, at: i64) -> ListenRow {
        ListenRow {
            id: at,
            app_session_id: "s".into(),
            origin_id: "o".into(),
            source: source.into(),
            source_item_id: "1".into(),
            track_id: Some(1),
            album_id: Some(album_id.into()),
            artist_id: None,
            isrc: None,
            recording_mbid: None,
            title: "T".into(),
            artist: artist.into(),
            album: Some(album.into()),
            album_artist: None,
            artwork_key: None,
            duration_ms: 200_000,
            started_at: at,
            ended_at: None,
            played_ms: 200_000,
            end_position_ms: None,
            end_reason: Some(EndReason::Natural),
            context_kind: String::new(),
            context_id: String::new(),
            bit_depth: None,
            sample_rate: None,
            output_backend: None,
        }
    }

    #[test]
    fn favourites_are_ordered_by_what_the_user_plays() {
        let listens = vec![
            play("Often", "a", "A", "qobuz", NOW - DAY_SECS),
            play("Often", "a", "A", "qobuz", NOW - 2 * DAY_SECS),
            play("Sometimes", "b", "B", "qobuz", NOW - DAY_SECS),
        ];
        let profile = TasteProfile::build(NOW, &TasteParams::default(), &listens, &[]);
        let ranked = rank_by_artist_taste(vec!["Never", "Sometimes", "Often", "Also never"], |n| n, &profile);
        assert_eq!(ranked, vec!["Often", "Sometimes", "Never", "Also never"]);
    }

    #[test]
    fn without_history_the_order_is_unchanged() {
        let profile = TasteProfile::build(NOW, &TasteParams::default(), &[], &[]);
        let ranked = rank_by_artist_taste(vec!["b", "a", "c"], |n| n, &profile);
        assert_eq!(ranked, vec!["b", "a", "c"]);
        assert_eq!(rediscover_order(vec!["x", "y"], |a| a, &[], NOW), vec!["x", "y"]);
        assert_eq!(similar_seed(&[], NOW), None);
    }

    #[test]
    fn rediscover_drops_recent_albums_and_leads_with_old_favourites() {
        let old = NOW - 100 * DAY_SECS;
        let listens = vec![
            play("X", "recent", "Recent", "qobuz", NOW - DAY_SECS),
            play("X", "loved", "Loved", "qobuz", old),
            play("X", "loved", "Loved", "qobuz", old + 1),
            play("X", "once", "Once", "qobuz", old),
        ];
        let order = rediscover_order(vec!["never", "once", "recent", "loved"], |a| a, &listens, NOW);
        assert_eq!(order, vec!["loved", "once", "never"]);
    }

    #[test]
    fn the_seed_is_the_most_played_qobuz_album_of_the_last_two_weeks() {
        let listens = vec![
            play("X", "top", "Top Album", "qobuz", NOW - 3 * DAY_SECS),
            play("X", "top", "Top Album", "qobuz", NOW - 2 * DAY_SECS),
            play("X", "latest", "Latest", "qobuz", NOW - 60),
            play("X", "local", "Local", "local", NOW - 60),
            play("X", "local", "Local", "local", NOW - 120),
            play("X", "local", "Local", "local", NOW - 180),
            play("X", "old", "Old", "qobuz", NOW - 20 * DAY_SECS),
            play("X", "old", "Old", "qobuz", NOW - 21 * DAY_SECS),
            play("X", "old", "Old", "qobuz", NOW - 22 * DAY_SECS),
        ];
        assert_eq!(similar_seed(&listens, NOW), Some(("top".into(), "Top Album".into())));
    }
}
