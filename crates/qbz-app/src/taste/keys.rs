//! Identity keys that match the same artist or track across sources.

use qbz_text_utils::artist_key::normalize_artist_key;

use crate::listen_log::ListenRow;

/// Artist identity across sources: the catalog's `normalize_artist_key`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ArtistKey(String);

impl ArtistKey {
    /// `None` when the name has no alphanumeric characters.
    pub fn from_name(name: &str) -> Option<Self> {
        let key = normalize_artist_key(name);
        if key.is_empty() {
            return None;
        }
        Some(Self(key))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Track identity across sources, strongest id first.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TrackKey {
    Isrc(String),
    RecordingMbid(String),
    /// Only equal for the same source and native id.
    Source { source: String, item_id: String },
}

impl TrackKey {
    pub fn new(
        isrc: Option<&str>,
        recording_mbid: Option<&str>,
        source: &str,
        item_id: &str,
    ) -> Self {
        if let Some(isrc) = non_empty(isrc) {
            return Self::Isrc(isrc.to_ascii_uppercase());
        }
        if let Some(mbid) = non_empty(recording_mbid) {
            return Self::RecordingMbid(mbid.to_ascii_lowercase());
        }
        Self::Source {
            source: source.to_string(),
            item_id: item_id.to_string(),
        }
    }

    pub fn from_listen(row: &ListenRow) -> Self {
        Self::new(
            row.isrc.as_deref(),
            row.recording_mbid.as_deref(),
            &row.source,
            &row.source_item_id,
        )
    }
}

fn non_empty(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|v| !v.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn artist_key_folds_spelling_differences() {
        assert_eq!(ArtistKey::from_name("Beyoncé"), ArtistKey::from_name("BEYONCE"));
        assert_eq!(ArtistKey::from_name(" -- "), None);
    }

    #[test]
    fn track_key_prefers_isrc_then_mbid_then_source() {
        assert_eq!(
            TrackKey::new(Some("usrc17607839"), Some("M"), "qobuz", "1"),
            TrackKey::Isrc("USRC17607839".into())
        );
        assert_eq!(
            TrackKey::new(Some("  "), Some("ABC"), "qobuz", "1"),
            TrackKey::RecordingMbid("abc".into())
        );
        assert_eq!(
            TrackKey::new(None, None, "jellyfin", "item-1"),
            TrackKey::Source {
                source: "jellyfin".into(),
                item_id: "item-1".into()
            }
        );
    }
}
