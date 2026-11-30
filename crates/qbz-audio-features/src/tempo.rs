//! Tempo from the onset envelope by autocorrelation.

const MIN_BPM: f32 = 60.0;
const MAX_BPM: f32 = 200.0;
/// Center of the tempo prior. It decides octave ties (60 vs 120 BPM).
const PRIOR_BPM: f32 = 120.0;
/// Width of the prior in octaves.
const PRIOR_OCTAVES: f32 = 1.0;
const MIN_SECONDS: f32 = 4.0;
/// Below this peak flux there are no real onsets (a drone, a steady tone),
/// and any correlation is ripple. A click or a drum hit gives thousands.
const MIN_ONSET_FLUX: f32 = 1.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Tempo {
    pub bpm: f32,
    pub confidence: f32,
}

/// `None` when the envelope is too short or no period correlates.
pub(crate) fn estimate(onset_envelope: &[f32], frames_per_second: f32) -> Option<Tempo> {
    if (onset_envelope.len() as f32) < MIN_SECONDS * frames_per_second {
        return None;
    }
    let peak = onset_envelope.iter().fold(0.0f32, |m, v| m.max(*v));
    if peak < MIN_ONSET_FLUX {
        return None;
    }
    let mean = onset_envelope.iter().sum::<f32>() / onset_envelope.len() as f32;
    let centered: Vec<f32> = onset_envelope.iter().map(|v| v - mean).collect();
    let energy = autocorrelation(&centered, 0);
    if !(energy > 0.0) {
        return None;
    }

    let min_lag = (frames_per_second * 60.0 / MAX_BPM).ceil() as usize;
    let max_lag = ((frames_per_second * 60.0 / MIN_BPM).floor() as usize).min(centered.len() / 2);
    if min_lag + 2 > max_lag {
        return None;
    }
    let correlations: Vec<f32> = (0..=max_lag + 1)
        .map(|lag| if lag < min_lag.saturating_sub(1) { 0.0 } else { autocorrelation(&centered, lag) })
        .collect();

    let prior = |lag: f32| {
        let bpm = 60.0 * frames_per_second / lag;
        let octaves = (bpm / PRIOR_BPM).log2() / PRIOR_OCTAVES;
        (-0.5 * octaves * octaves).exp()
    };
    let best = (min_lag..=max_lag)
        .max_by(|a, b| {
            let score = |lag: usize| correlations[lag] * prior(lag as f32);
            score(*a).total_cmp(&score(*b))
        })?;
    if !(correlations[best] > 0.0) {
        return None;
    }

    let refined = best as f32 + parabolic_offset(&correlations, best);
    Some(Tempo {
        bpm: 60.0 * frames_per_second / refined,
        confidence: (correlations[best] / energy).clamp(0.0, 1.0),
    })
}

/// Mean product of the signal with itself shifted by `lag`.
fn autocorrelation(values: &[f32], lag: usize) -> f32 {
    let pairs = values.len() - lag;
    let sum: f32 = values[..pairs].iter().zip(&values[lag..]).map(|(a, b)| a * b).sum();
    sum / pairs as f32
}

/// Sub-frame position of a peak from its two neighbours, -0.5..=0.5.
fn parabolic_offset(values: &[f32], peak: usize) -> f32 {
    if peak == 0 || peak + 1 >= values.len() {
        return 0.0;
    }
    let (left, center, right) = (values[peak - 1], values[peak], values[peak + 1]);
    let curvature = left - 2.0 * center + right;
    if curvature >= 0.0 {
        return 0.0;
    }
    (0.5 * (left - right) / curvature).clamp(-0.5, 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectral::analyse_frames;
    use crate::test_signals::*;

    fn bpm_of(samples: &[f32]) -> Option<f32> {
        let frames = analyse_frames(samples, RATE);
        estimate(&frames.onset_envelope, frames.frames_per_second).map(|t| t.bpm)
    }

    #[test]
    fn click_tracks_across_the_range() {
        for target in [70.0, 95.0, 120.0, 140.0, 160.0] {
            let bpm = bpm_of(&click_track(target, 30.0)).unwrap();
            assert!((bpm - target).abs() <= 1.0, "{target} -> {bpm}");
        }
    }

    #[test]
    fn a_steady_tone_has_no_reliable_tempo() {
        let tempo = {
            let frames = analyse_frames(&sine(440.0, 0.5, 10.0), RATE);
            estimate(&frames.onset_envelope, frames.frames_per_second)
        };
        assert!(tempo.is_none_or(|t| t.confidence < 0.3), "{tempo:?}");
    }

    #[test]
    fn short_envelopes_give_none() {
        assert_eq!(estimate(&[1.0; 10], 86.0), None);
    }

    #[test]
    fn parabolic_offset_finds_the_true_peak() {
        let values = [0.0, 0.75, 1.0, 0.75, 0.0];
        assert_eq!(parabolic_offset(&values, 2), 0.0);
        let skewed = [0.0, 0.5, 1.0, 0.9, 0.0];
        assert!(parabolic_offset(&skewed, 2) > 0.0);
    }
}
