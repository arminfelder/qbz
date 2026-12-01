//! Results-page paging: where the next API page starts, and appending a
//! page without duplicates.
//!
//! The API offset counts what the API returned, not what is shown: rows a
//! blacklist removes locally still occupy API positions. Using the shown
//! row count as the offset re-requests rows and shows them twice.

use std::collections::HashSet;
use std::hash::Hash;

/// Next offset after a page whose items were filtered by the server side of
/// the app (`search_all`): the API returns full pages of `limit` until the
/// end, so the next page starts `limit` further. Falls back to the item count
/// when no limit was reported.
pub fn next_offset_after_filtered_page(offset: u32, limit: u32, returned_after_filter: usize) -> u32 {
    if limit > 0 {
        return offset.saturating_add(limit);
    }
    offset.saturating_add(returned_after_filter as u32)
}

/// Next offset after a page that is filtered locally: every item the API
/// returned counts, shown or not.
pub fn next_offset(offset: u32, returned_by_api: usize) -> u32 {
    offset.saturating_add(returned_by_api as u32)
}

/// Append `incoming` rows whose key is not already in `existing`, in order.
/// Returns how many were appended.
pub fn append_unique<T, K, F>(existing: &mut Vec<T>, incoming: Vec<T>, key: F) -> usize
where
    K: Eq + Hash,
    F: Fn(&T) -> K,
{
    let mut seen: HashSet<K> = existing.iter().map(&key).collect();
    let before = existing.len();
    existing.extend(incoming.into_iter().filter(|row| seen.insert(key(row))));
    existing.len() - before
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filtered_first_page_advances_by_the_limit() {
        // 30 requested, 3 blacklisted: 27 shown, the API still used 30 slots.
        assert_eq!(next_offset_after_filtered_page(0, 30, 27), 30);
        assert_eq!(next_offset_after_filtered_page(0, 0, 12), 12);
    }

    #[test]
    fn locally_filtered_pages_advance_by_what_the_api_returned() {
        assert_eq!(next_offset(30, 30), 60);
        assert_eq!(next_offset(60, 7), 67);
    }

    #[test]
    fn append_skips_rows_already_shown_and_duplicates_within_the_page() {
        let mut rows = vec!["a", "b"];
        let appended = append_unique(&mut rows, vec!["b", "c", "c", "d"], |r| r.to_string());
        assert_eq!(appended, 2);
        assert_eq!(rows, vec!["a", "b", "c", "d"]);
    }

    #[test]
    fn shown_count_as_offset_would_repeat_rows() {
        // Page 1: API items 0..30, 3 filtered -> 27 shown.
        let shown = 27u32;
        let api_next = next_offset_after_filtered_page(0, 30, shown as usize);
        // The old cursor (shown rows) asks for 27..57 and gets 27..29 again.
        assert!(shown < api_next);
        assert_eq!(api_next - shown, 3);
    }
}
