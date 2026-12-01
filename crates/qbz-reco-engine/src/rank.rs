//! One relevance score per candidate.

use std::collections::BTreeMap;

use crate::candidate::{Candidate, Signal};

pub trait Ranker: Send + Sync {
    /// Higher is more relevant.
    fn score(&self, candidate: &Candidate) -> f32;
}

/// Weighted sum of the signal scores, plus a bonus for each additional
/// signal that agrees. Used until the learned ranker (E7) has enough data.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearRanker {
    pub weights: BTreeMap<Signal, f32>,
    pub agreement_bonus: f32,
}

impl Default for LinearRanker {
    /// Starting weights. Own-history signals count more than external
    /// suggestions, because Qobuz suggestions are known to be weak.
    fn default() -> Self {
        let weights = BTreeMap::from([
            (Signal::CoPlay, 1.0),
            (Signal::ArtistGraph, 0.8),
            (Signal::Collaborative, 0.8),
            (Signal::Audio, 0.6),
            (Signal::Tags, 0.5),
            (Signal::ServiceSuggest, 0.2),
        ]);
        Self {
            weights,
            agreement_bonus: 0.15,
        }
    }
}

impl Ranker for LinearRanker {
    fn score(&self, candidate: &Candidate) -> f32 {
        let weighted: f32 = candidate
            .signals
            .iter()
            .map(|(signal, score)| self.weights.get(signal).copied().unwrap_or(0.0) * score)
            .sum();
        let positive = candidate.signals.values().filter(|s| **s > 0.0).count();
        let extra_agreement = positive.saturating_sub(1) as f32;
        weighted + self.agreement_bonus * extra_agreement
    }
}

/// Candidates with their scores, best first. Ties keep input order.
pub fn rank_all(ranker: &dyn Ranker, candidates: Vec<Candidate>) -> Vec<(Candidate, f32)> {
    let mut ranked: Vec<(Candidate, f32)> = candidates
        .into_iter()
        .map(|candidate| {
            let score = ranker.score(&candidate);
            (candidate, score)
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with(signals: &[(Signal, f32)]) -> Candidate {
        let mut c = Candidate::new("A", "T");
        c.signals.extend(signals.iter().copied());
        c
    }

    #[test]
    fn agreement_between_signals_beats_one_strong_suggestion() {
        let ranker = LinearRanker::default();
        let suggested_only = with(&[(Signal::ServiceSuggest, 1.0)]);
        let agreed = with(&[(Signal::Tags, 0.4), (Signal::Audio, 0.4)]);
        assert!(ranker.score(&agreed) > ranker.score(&suggested_only));
    }

    #[test]
    fn rank_all_sorts_best_first() {
        let ranker = LinearRanker::default();
        let ranked = rank_all(
            &ranker,
            vec![with(&[(Signal::Tags, 0.1)]), with(&[(Signal::CoPlay, 0.9)])],
        );
        assert!(ranked[0].1 > ranked[1].1);
        assert!(ranked[0].0.signals.contains_key(&Signal::CoPlay));
    }
}
