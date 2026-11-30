//! Learned ranking: a logistic model over the per-signal scores, trained
//! from what the user played or skipped, blended with the fixed weights.
//!
//! The learned share is 0 until there is enough evidence and never more
//! than [`MAX_LEARNED_SHARE`], so a bad fit cannot take over the ranking.
//!
//! With a [`Context`], every signal also gets a weight per part of the day
//! and for weekends, so the model can learn for example that co-play picks
//! work in the evening but not in the morning.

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

/// When a track was played or is about to be offered. Local time, decided
/// by the host; the engine has no clock and no time zone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Context {
    pub daypart: Daypart,
    pub weekend: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Daypart {
    /// 00:00 to 05:59.
    Night,
    /// 06:00 to 11:59.
    Morning,
    /// 12:00 to 17:59.
    Afternoon,
    /// 18:00 to 23:59.
    Evening,
}

impl Daypart {
    /// From the local hour, 0..=23. Hours above 23 count as evening.
    pub fn from_hour(hour: u32) -> Self {
        match hour {
            0..=5 => Daypart::Night,
            6..=11 => Daypart::Morning,
            12..=17 => Daypart::Afternoon,
            _ => Daypart::Evening,
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

const DAYPARTS: usize = 4;
/// Per signal: one input per daypart plus one for weekends.
const CONTEXT_SLOTS: usize = DAYPARTS + 1;
const BASE_INPUTS: usize = 7;
const INPUTS: usize = BASE_INPUTS + 6 * CONTEXT_SLOTS;

/// One shown track and whether the user played it (true) or skipped it.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub signals: BTreeMap<Signal, f32>,
    pub played: bool,
    /// When the user played or skipped it.
    pub context: Option<Context>,
}

/// Inputs: one score per signal (0 when absent), the agreement count
/// (positive signals beyond the first, scaled to 0..1), then each signal
/// score crossed with the daypart and with the weekend flag.
fn inputs(signals: &BTreeMap<Signal, f32>, context: Option<Context>) -> [f32; INPUTS] {
    let mut x = [0.0; INPUTS];
    for (slot, signal) in SIGNALS.iter().enumerate() {
        x[slot] = signals.get(signal).copied().unwrap_or(0.0).clamp(0.0, 1.0);
    }
    let positive = signals.values().filter(|s| **s > 0.0).count();
    x[6] = positive.saturating_sub(1) as f32 / (SIGNALS.len() - 1) as f32;
    let Some(context) = context else {
        return x;
    };
    for slot in 0..SIGNALS.len() {
        let block = BASE_INPUTS + slot * CONTEXT_SLOTS;
        x[block + context.daypart.index()] = x[slot];
        if context.weekend {
            x[block + DAYPARTS] = x[slot];
        }
    }
    x
}

#[derive(Debug, Clone, PartialEq)]
pub struct LogisticModel {
    pub bias: f32,
    pub weights: [f32; INPUTS],
}

impl LogisticModel {
    /// Full-batch gradient descent with L2 regularization. Deterministic.
    pub fn train(samples: &[Sample]) -> Self {
        let rows: Vec<([f32; INPUTS], f32)> = samples
            .iter()
            .map(|s| (inputs(&s.signals, s.context), if s.played { 1.0 } else { 0.0 }))
            .collect();
        let mut model = Self {
            bias: 0.0,
            weights: [0.0; INPUTS],
        };
        if rows.is_empty() {
            return model;
        }
        let n = rows.len() as f32;
        for _ in 0..EPOCHS {
            let mut grad_bias = 0.0;
            let mut grad = [0.0f32; INPUTS];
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

    fn probability_of(&self, x: &[f32; INPUTS]) -> f32 {
        let z = self.bias + self.weights.iter().zip(x).map(|(w, xi)| w * xi).sum::<f32>();
        1.0 / (1.0 + (-z).exp())
    }

    /// Probability that the user plays a track with these signal scores
    /// in this context.
    pub fn probability(&self, signals: &BTreeMap<Signal, f32>, context: Option<Context>) -> f32 {
        self.probability_of(&inputs(signals, context))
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
    /// The context the mix is built in.
    now: Option<Context>,
}

impl BlendedRanker {
    /// `now` is the context the ranked mix will be listened in.
    pub fn fit(prior: LinearRanker, samples: &[Sample], now: Option<Context>) -> Self {
        let share = learned_share(samples);
        let model = if share > 0.0 {
            LogisticModel::train(samples)
        } else {
            LogisticModel {
                bias: 0.0,
                weights: [0.0; INPUTS],
            }
        };
        let prior_max = prior.weights.values().sum::<f32>()
            + prior.agreement_bonus * (SIGNALS.len() - 1) as f32;
        Self {
            prior,
            prior_max: prior_max.max(f32::EPSILON),
            model,
            share,
            now,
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
        (1.0 - self.share) * prior
            + self.share * self.model.probability(&candidate.signals, self.now)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(signal: Signal, score: f32, played: bool) -> Sample {
        Sample {
            signals: BTreeMap::from([(signal, score)]),
            played,
            context: None,
        }
    }

    fn at(daypart: Daypart, weekend: bool) -> Option<Context> {
        Some(Context { daypart, weekend })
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
        let coplay = model.probability(&BTreeMap::from([(Signal::CoPlay, 0.8)]), None);
        let suggest = model.probability(&BTreeMap::from([(Signal::ServiceSuggest, 0.8)]), None);
        assert!(coplay > 0.7, "{coplay}");
        assert!(suggest < 0.3, "{suggest}");
    }

    #[test]
    fn without_evidence_the_blend_keeps_the_prior_order() {
        let prior = LinearRanker::default();
        let ranker = BlendedRanker::fit(prior.clone(), &[], None);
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
    fn dayparts_follow_the_clock() {
        assert_eq!(Daypart::from_hour(0), Daypart::Night);
        assert_eq!(Daypart::from_hour(5), Daypart::Night);
        assert_eq!(Daypart::from_hour(6), Daypart::Morning);
        assert_eq!(Daypart::from_hour(12), Daypart::Afternoon);
        assert_eq!(Daypart::from_hour(18), Daypart::Evening);
        assert_eq!(Daypart::from_hour(23), Daypart::Evening);
    }

    #[test]
    fn the_model_learns_a_signal_that_works_only_in_the_evening() {
        // Co-play picks are played in the evening and skipped in the morning.
        let samples: Vec<Sample> = (0..400)
            .flat_map(|n| {
                let evening = n % 2 == 0;
                let daypart = if evening { Daypart::Evening } else { Daypart::Morning };
                [Sample {
                    signals: BTreeMap::from([(Signal::CoPlay, 0.8)]),
                    played: evening == (n % 10 != 1),
                    context: at(daypart, false),
                }]
            })
            .collect();
        let model = LogisticModel::train(&samples);
        let signals = BTreeMap::from([(Signal::CoPlay, 0.8)]);
        let evening = model.probability(&signals, at(Daypart::Evening, false));
        let morning = model.probability(&signals, at(Daypart::Morning, false));
        assert!(evening > morning + 0.3, "evening {evening}, morning {morning}");
    }

    #[test]
    fn context_free_samples_still_train_the_base_weights() {
        let model = LogisticModel::train(&coplay_lover(300));
        let signals = BTreeMap::from([(Signal::CoPlay, 0.8)]);
        let without = model.probability(&signals, None);
        let with = model.probability(&signals, at(Daypart::Morning, true));
        assert!((without - with).abs() < 1e-6, "untrained context weights must stay 0");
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
        let ranker = BlendedRanker::fit(LinearRanker::default(), &samples, None);
        assert_eq!(ranker.share(), MAX_LEARNED_SHARE);
        let mut coplay = Candidate::new("a", "1");
        coplay.signals.insert(Signal::CoPlay, 0.7);
        let mut tags = Candidate::new("b", "2");
        tags.signals.insert(Signal::Tags, 0.7);
        assert!(ranker.score(&tags) > ranker.score(&coplay));
    }
}
