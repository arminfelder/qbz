//! Relevance of a library track to a search query.
//!
//! The FTS index finds candidates (every word somewhere); this decides
//! their order. Exact beats prefix beats substring; title beats artist
//! beats album; each query word found adds a little. Comparison folds case
//! and accents like the catalog (`normalize_artist_key`).

use qbz_text_utils::artist_key::normalize_artist_key;

/// The searchable text of one track.
#[derive(Debug, Clone, Copy)]
pub struct TrackText<'a> {
    pub title: &'a str,
    pub artist: &'a str,
    pub album: &'a str,
    pub album_artist: &'a str,
}

/// Points per field for a whole-query match: (exact, prefix, substring).
const TITLE: (f32, f32, f32) = (100.0, 60.0, 30.0);
const ARTIST: (f32, f32, f32) = (80.0, 40.0, 20.0);
const ALBUM: (f32, f32, f32) = (50.0, 25.0, 15.0);
const ALBUM_ARTIST: (f32, f32, f32) = (40.0, 20.0, 10.0);
/// Points per query word, by the best field it occurs in.
const WORD_IN_TITLE: f32 = 10.0;
const WORD_IN_ARTIST: f32 = 8.0;
const WORD_IN_ALBUM: f32 = 5.0;
const WORD_IN_ALBUM_ARTIST: f32 = 4.0;
/// A small pull towards shorter titles among otherwise equal matches.
const TITLE_LENGTH_PENALTY: f32 = 0.01;

pub fn score(query: &str, track: TrackText<'_>) -> f32 {
    let query = normalize_artist_key(query);
    if query.is_empty() {
        return 0.0;
    }
    let title = normalize_artist_key(track.title);
    let artist = normalize_artist_key(track.artist);
    let album = normalize_artist_key(track.album);
    let album_artist = normalize_artist_key(track.album_artist);

    let mut total = field_score(&query, &title, TITLE)
        + field_score(&query, &artist, ARTIST)
        + field_score(&query, &album, ALBUM)
        + field_score(&query, &album_artist, ALBUM_ARTIST);
    for word in query.split(' ') {
        total += [
            (&title, WORD_IN_TITLE),
            (&artist, WORD_IN_ARTIST),
            (&album, WORD_IN_ALBUM),
            (&album_artist, WORD_IN_ALBUM_ARTIST),
        ]
        .iter()
        .filter(|(field, _)| field.contains(word))
        .map(|(_, points)| *points)
        .fold(0.0, f32::max);
    }
    total - title.chars().count() as f32 * TITLE_LENGTH_PENALTY
}

fn field_score(query: &str, field: &str, points: (f32, f32, f32)) -> f32 {
    let (exact, prefix, substring) = points;
    if field == query {
        exact
    } else if field.starts_with(query) {
        prefix
    } else if field.contains(query) {
        substring
    } else {
        0.0
    }
}

/// Sort `items` best match first. Equal scores keep their input order.
pub fn rank_by_relevance<T>(query: &str, items: &mut Vec<T>, text: impl Fn(&T) -> TrackText<'_>) {
    let mut scored: Vec<(f32, usize, T)> = items
        .drain(..)
        .enumerate()
        .map(|(index, item)| (score(query, text(&item)), index, item))
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    items.extend(scored.into_iter().map(|(_, _, item)| item));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text<'a>(title: &'a str, artist: &'a str, album: &'a str) -> TrackText<'a> {
        TrackText {
            title,
            artist,
            album,
            album_artist: artist,
        }
    }

    #[test]
    fn an_exact_title_beats_a_title_that_only_contains_the_query() {
        let exact = score("halo", text("Halo", "Beyoncé", "I Am"));
        let contains = score("halo", text("Halo of Flies", "Alice Cooper", "Killer"));
        let elsewhere = score("halo", text("Song", "Somebody", "Halo Sessions"));
        assert!(exact > contains && contains > elsewhere, "{exact} {contains} {elsewhere}");
    }

    #[test]
    fn accents_and_case_do_not_matter() {
        assert_eq!(
            score("BEYONCE", text("Halo", "Beyoncé", "I Am")),
            score("beyoncé", text("Halo", "Beyoncé", "I Am"))
        );
    }

    #[test]
    fn words_spread_over_fields_still_score() {
        let both = score("maiden number", text("The Number of the Beast", "Iron Maiden", "The Number of the Beast"));
        let one = score("maiden number", text("Number Nine", "Somebody", "Numbers"));
        assert!(both > one, "{both} {one}");
    }

    #[test]
    fn ranking_puts_the_best_match_first_and_keeps_ties_stable() {
        let mut rows = vec![
            ("Halo of Flies", "Alice Cooper"),
            ("Tie A", "Halo Band"),
            ("Halo", "Beyoncé"),
            ("Tie B", "Halo Band"),
        ];
        rank_by_relevance("halo", &mut rows, |(title, artist)| text(title, artist, ""));
        let titles: Vec<&str> = rows.iter().map(|(title, _)| *title).collect();
        assert_eq!(titles[0], "Halo");
        let tie_a = titles.iter().position(|t| *t == "Tie A").unwrap();
        let tie_b = titles.iter().position(|t| *t == "Tie B").unwrap();
        assert!(tie_a < tie_b, "equal scores keep input order");
    }

    #[test]
    fn an_empty_query_scores_nothing() {
        assert_eq!(score("  ", text("Halo", "Beyoncé", "I Am")), 0.0);
    }
}
