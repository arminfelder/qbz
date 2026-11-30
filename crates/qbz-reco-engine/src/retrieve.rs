//! Candidate sources and the playable-item resolver.

use std::collections::HashMap;

use async_trait::async_trait;

use crate::candidate::{Candidate, CandidateKey, Seed, Signal};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetrieveError(pub String);

impl std::fmt::Display for RetrieveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// One proposal: what and how strongly, 0.0..=1.0.
#[derive(Debug, Clone, PartialEq)]
pub struct Scored {
    pub candidate: Candidate,
    pub score: f32,
}

#[async_trait]
pub trait Retriever: Send + Sync {
    /// The signal this retriever's scores feed.
    fn signal(&self) -> Signal;

    /// Name for logs.
    fn name(&self) -> &str;

    async fn retrieve(&self, seeds: &[Seed], limit: usize) -> Result<Vec<Scored>, RetrieveError>;
}

/// Turns a candidate into something the host can play.
#[async_trait]
pub trait Resolver: Send + Sync {
    type Playable: Send;

    /// `None` when no playable match exists.
    async fn resolve(&self, candidate: &Candidate) -> Option<Self::Playable>;
}

/// Merge proposals by [`CandidateKey`]. Scores are clamped to 0.0..=1.0 and
/// stored under the retriever's signal. Output order is the order in which
/// each key was first seen.
pub fn merge(batches: Vec<(Signal, Vec<Scored>)>) -> Vec<Candidate> {
    let mut merged: Vec<Candidate> = Vec::new();
    let mut index: HashMap<CandidateKey, usize> = HashMap::new();
    for (signal, batch) in batches {
        for scored in batch {
            let mut candidate = scored.candidate;
            candidate.signals.insert(signal, clamp_score(scored.score));
            let key = candidate.key();
            match index.get(&key) {
                Some(&position) => merged[position].absorb(candidate),
                None => {
                    index.insert(key, merged.len());
                    merged.push(candidate);
                }
            }
        }
    }
    merged
}

fn clamp_score(score: f32) -> f32 {
    if score.is_nan() {
        return 0.0;
    }
    score.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scored(artist: &str, title: &str, score: f32) -> Scored {
        Scored {
            candidate: Candidate::new(artist, title),
            score,
        }
    }

    #[test]
    fn the_same_track_from_two_retrievers_becomes_one_candidate() {
        let merged = merge(vec![
            (Signal::Tags, vec![scored("Band", "Song", 0.5)]),
            (Signal::Audio, vec![scored("BAND", "song", 0.9), scored("Other", "X", 0.1)]),
        ]);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].signals.len(), 2);
        assert_eq!(merged[0].signals[&Signal::Audio], 0.9);
        assert_eq!(merged[1].artist, "Other");
    }

    #[test]
    fn scores_are_clamped() {
        let merged = merge(vec![(
            Signal::Tags,
            vec![scored("A", "1", 3.0), scored("A", "2", -1.0), scored("A", "3", f32::NAN)],
        )]);
        let scores: Vec<f32> = merged.iter().map(|c| c.signals[&Signal::Tags]).collect();
        assert_eq!(scores, vec![1.0, 0.0, 0.0]);
    }
}
