//! Learned ranking: a logistic model over the per-signal scores, trained
//! from what the user played or skipped, blended with the fixed weights.
//!
//! The learned share is 0 until there is enough evidence and never more
//! than [`MAX_LEARNED_SHARE`], so a bad fit cannot take over the ranking.

use std::collections::BTreeMap;

use crate::candidate::{Candidate, Signal};
use crate::rank::{LinearRanker, Ranker};

/// Labelled outcomes needed before the model has any say.
pub const MIN_LABELS: usize = 200;
/// Each class (played, skipped) needs at least this many labels.
pub const MIN_PER_CLASS: usize = 20;
pub const MAX_LEARNED_SHARE: f32 = 0.5;
/// At this many labels the learned share reaches its maximum.
const FULL_SHARE_LABELS: usize = 1_000;

const SIGNALS: [Signal; 6] = [
    Signal::ArtistGraph,
    Signal::CoPlay,
    Signal::Collaborative,
    Signal::Tags,
    Signal::Audio,
    Signal::ServiceSuggest,
];
const EPOCHS: usize = 500;
const LEARNING_RATE: f32 = 0.5;
const L2: f32 = 0.01;

/// One shown track and whether the user played it (true) or skipped it.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub signals: BTreeMap<Signal, f32>,
    pub played: bool,
}

/// Inputs: one score per signal (0 when absent) and the agreement count
/// (positive signals beyond the first, scaled to 0..1).
fn inputs(signals: &BTreeMap<Signal, f32>) -> [f32; 7] {
    let mut x = [0.0; 7];
    for (slot, signal) in SIGNALS.iter().enumerate() {
        x[slot] = signals.get(signal).copied().unwrap_or(0.0).clamp(0.0, 1.0);
    }
    let positive = signals.values().filter(|s| **s > 0.0).count();
    x[6] = positive.saturating_sub(1) as f32 / (SIGNALS.len() - 1) as f32;
    x
}

#[derive(Debug, Clone, PartialEq)]
pub struct LogisticModel {
    pub bias: f32,
    pub weights: [f32; 7],
}

impl LogisticModel {
    /// Full-batch gradient descent with L2 regularization. Deterministic.
    pub fn train(samples: &[Sample]) -> Self {
        let rows: Vec<([f32; 7], f32)> = samples
            .iter()
            .map(|s| (inputs(&s.signals), if s.played { 1.0 } else { 0.0 }))
            .collect();
        let mut model = Self {
            bias: 0.0,
            weights: [0.0; 7],
        };
        if rows.is_empty() {
            return model;
        }
        let n = rows.len() as f32;
        for _ in 0..EPOCHS {
            let mut grad_bias = 0.0;
            let mut grad = [0.0f32; 7];
            for (x, y) in &rows {
                let error = model.probability_of(x) - y;
                grad_bias += error;
                for (g, xi) in grad.iter_mut().zip(x) {
                    *g += error * xi;
                }
            }
            model.bias -= LEARNING_RATE * grad_bias / n;
            for (w, g) in model.weights.iter_mut().zip(grad) {
                *w -= LEARNING_RATE * (g / n + L2 * *w);
            }
        }
        model
    }

    fn probability_of(&self, x: &[f32; 7]) -> f32 {
        let z = self.bias + self.weights.iter().zip(x).map(|(w, xi)| w * xi).sum::<f32>();
        1.0 / (1.0 + (-z).exp())
    }

    /// Probability that the user plays a track with these signal scores.
    pub fn probability(&self, signals: &BTreeMap<Signal, f32>) -> f32 {
        self.probability_of(&inputs(signals))
    }
}

/// Share of the learned score in the blend, from the evidence available.
pub fn learned_share(samples: &[Sample]) -> f32 {
    let played = samples.iter().filter(|s| s.played).count();
    let skipped = samples.len() - played;
    if samples.len() < MIN_LABELS || played < MIN_PER_CLASS || skipped < MIN_PER_CLASS {
        return 0.0;
    }
    let ramp = samples.len() as f32 / FULL_SHARE_LABELS as f32;
    (ramp * MAX_LEARNED_SHARE).min(MAX_LEARNED_SHARE)
}

/// Fixed weights blended with the learned model.
pub struct BlendedRanker {
    prior: LinearRanker,
    /// Largest score the prior can give, to scale it to 0..1.
    prior_max: f32,
    model: LogisticModel,
    share: f32,
}

impl BlendedRanker {
    pub fn fit(prior: LinearRanker, samples: &[Sample]) -> Self {
        let share = learned_share(samples);
        let model = if share > 0.0 {
            LogisticModel::train(samples)
        } else {
            LogisticModel {
                bias: 0.0,
                weights: [0.0; 7],
            }
        };
        let prior_max = prior.weights.values().sum::<f32>()
            + prior.agreement_bonus * (SIGNALS.len() - 1) as f32;
        Self {
            prior,
            prior_max: prior_max.max(f32::EPSILON),
            model,
            share,
        }
    }

    pub fn share(&self) -> f32 {
        self.share
    }

    pub fn model(&self) -> &LogisticModel {
        &self.model
    }
}

impl Ranker for BlendedRanker {
    fn score(&self, candidate: &Candidate) -> f32 {
        let prior = self.prior.score(candidate) / self.prior_max;
        if self.share == 0.0 {
            return prior;
        }
        (1.0 - self.share) * prior + self.share * self.model.probability(&candidate.signals)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(signal: Signal, score: f32, played: bool) -> Sample {
        Sample {
            signals: BTreeMap::from([(signal, score)]),
            played,
        }
    }

    /// The user plays co-play picks and skips Qobuz suggestions.
    fn coplay_lover(count: usize) -> Vec<Sample> {
        (0..count)
            .flat_map(|n| {
                let score = 0.5 + (n % 5) as f32 * 0.1;
                [
                    sample(Signal::CoPlay, score, n % 10 != 0),
                    sample(Signal::ServiceSuggest, score, n % 10 == 0),
                ]
            })
            .collect()
    }

    #[test]
    fn too_little_evidence_has_no_say() {
        assert_eq!(learned_share(&coplay_lover(50)), 0.0);
        let one_class: Vec<Sample> = (0..300).map(|_| sample(Signal::Tags, 0.5, true)).collect();
        assert_eq!(learned_share(&one_class), 0.0);
    }

    #[test]
    fn the_learned_share_ramps_up_and_is_capped() {
        let some = learned_share(&coplay_lover(150));
        let lots = learned_share(&coplay_lover(5_000));
        assert!(some > 0.0 && some < MAX_LEARNED_SHARE, "{some}");
        assert_eq!(lots, MAX_LEARNED_SHARE);
    }

    #[test]
    fn the_model_learns_which_signal_predicts_plays() {
        let model = LogisticModel::train(&coplay_lover(300));
        let coplay = model.probability(&BTreeMap::from([(Signal::CoPlay, 0.8)]));
        let suggest = model.probability(&BTreeMap::from([(Signal::ServiceSuggest, 0.8)]));
        assert!(coplay > 0.7, "{coplay}");
        assert!(suggest < 0.3, "{suggest}");
    }

    #[test]
    fn without_evidence_the_blend_keeps_the_prior_order() {
        let prior = LinearRanker::default();
        let ranker = BlendedRanker::fit(prior.clone(), &[]);
        let mut a = Candidate::new("a", "1");
        a.signals.insert(Signal::CoPlay, 0.9);
        let mut b = Candidate::new("b", "2");
        b.signals.insert(Signal::Tags, 0.9);
        assert_eq!(ranker.share(), 0.0);
        assert_eq!(
            ranker.score(&a) > ranker.score(&b),
            prior.score(&a) > prior.score(&b)
        );
    }

    #[test]
    fn learning_can_overturn_a_prior_preference() {
        // The prior favours CoPlay (1.0) over Tags (0.5); this user skips
        // co-play picks and plays tag matches.
        let samples: Vec<Sample> = (0..800)
            .flat_map(|n| {
                [
                    sample(Signal::CoPlay, 0.7, n % 8 == 0),
                    sample(Signal::Tags, 0.7, n % 8 != 0),
                ]
            })
            .collect();
        let ranker = BlendedRanker::fit(LinearRanker::default(), &samples);
        assert_eq!(ranker.share(), MAX_LEARNED_SHARE);
        let mut coplay = Candidate::new("a", "1");
        coplay.signals.insert(Signal::CoPlay, 0.7);
        let mut tags = Candidate::new("b", "2");
        tags.signals.insert(Signal::Tags, 0.7);
        assert!(ranker.score(&tags) > ranker.score(&coplay));
    }
}
