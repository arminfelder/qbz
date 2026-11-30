//! What a retriever proposes, and how proposals from different sources are
//! recognised as the same track.

use std::collections::BTreeMap;

use qbz_text_utils::artist_key::normalize_artist_key;

/// One kind of evidence that a candidate fits the user.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Signal {
    /// Closeness in the artist similarity graph.
    ArtistGraph,
    /// Played in the same sessions as the user's tracks.
    CoPlay,
    /// Collaborative filtering (ListenBrainz, Last.fm similar tracks).
    Collaborative,
    /// Tag profile similarity.
    Tags,
    /// Audio feature similarity.
    Audio,
    /// The suggestion endpoints of the streaming service.
    ServiceSuggest,
}

/// What the request is about. Retrievers decide what to do with each seed.
#[derive(Debug, Clone, PartialEq)]
pub struct Seed {
    pub artist: String,
    pub title: Option<String>,
    pub isrc: Option<String>,
    /// Relative importance, greater than 0.
    pub weight: f32,
}

/// Identity used to merge candidates from different retrievers.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CandidateKey {
    Isrc(String),
    RecordingMbid(String),
    /// Normalized artist and title.
    Name { artist: String, title: String },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub artist: String,
    pub title: String,
    pub isrc: Option<String>,
    pub recording_mbid: Option<String>,
    /// Score per signal, each in 0.0..=1.0.
    pub signals: BTreeMap<Signal, f32>,
}

impl Candidate {
    pub fn new(artist: impl Into<String>, title: impl Into<String>) -> Self {
        Self {
            artist: artist.into(),
            title: title.into(),
            isrc: None,
            recording_mbid: None,
            signals: BTreeMap::new(),
        }
    }

    pub fn with_isrc(mut self, isrc: impl Into<String>) -> Self {
        self.isrc = Some(isrc.into());
        self
    }

    pub fn with_mbid(mut self, mbid: impl Into<String>) -> Self {
        self.recording_mbid = Some(mbid.into());
        self
    }

    /// ISRC, else recording MBID, else normalized artist and title.
    pub fn key(&self) -> CandidateKey {
        if let Some(isrc) = non_empty(self.isrc.as_deref()) {
            return CandidateKey::Isrc(isrc.to_ascii_uppercase());
        }
        if let Some(mbid) = non_empty(self.recording_mbid.as_deref()) {
            return CandidateKey::RecordingMbid(mbid.to_ascii_lowercase());
        }
        CandidateKey::Name {
            artist: self.artist_key(),
            // The artist-key folding also suits titles: case, accents and
            // punctuation differ between sources.
            title: normalize_artist_key(&self.title),
        }
    }

    pub fn artist_key(&self) -> String {
        normalize_artist_key(&self.artist)
    }

    /// Take the stronger score per signal, and fill missing ids.
    pub fn absorb(&mut self, other: Candidate) {
        for (signal, score) in other.signals {
            let entry = self.signals.entry(signal).or_insert(score);
            *entry = entry.max(score);
        }
        if self.isrc.is_none() {
            self.isrc = other.isrc;
        }
        if self.recording_mbid.is_none() {
            self.recording_mbid = other.recording_mbid;
        }
    }
}

fn non_empty(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|v| !v.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_prefers_isrc_then_mbid_then_names() {
        let named = Candidate::new("Beyoncé", "Halo!");
        assert_eq!(
            named.key(),
            CandidateKey::Name {
                artist: "beyonce".into(),
                title: "halo".into()
            }
        );
        let mbid = named.clone().with_mbid("ABC");
        assert_eq!(mbid.key(), CandidateKey::RecordingMbid("abc".into()));
        let isrc = mbid.with_isrc("usrc1");
        assert_eq!(isrc.key(), CandidateKey::Isrc("USRC1".into()));
    }

    #[test]
    fn absorb_keeps_the_stronger_score_and_fills_ids() {
        let mut a = Candidate::new("A", "T");
        a.signals.insert(Signal::Tags, 0.2);
        let mut b = Candidate::new("A", "T").with_isrc("X");
        b.signals.insert(Signal::Tags, 0.7);
        b.signals.insert(Signal::Audio, 0.4);
        a.absorb(b);
        assert_eq!(a.signals[&Signal::Tags], 0.7);
        assert_eq!(a.signals[&Signal::Audio], 0.4);
        assert_eq!(a.isrc.as_deref(), Some("X"));
    }
}
