//! Key and mode from a chroma vector (Krumhansl-Kessler profiles).

/// Probe-tone ratings, tonic first (Krumhansl and Kessler, 1982).
const MAJOR_PROFILE: [f32; 12] = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const MINOR_PROFILE: [f32; 12] = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

const NOTE_NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Key {
    /// Pitch class of the tonic, C = 0.
    pub tonic: u8,
    pub minor: bool,
    /// Correlation of the best key minus the runner-up, 0.0..=2.0.
    /// Small values mean an ambiguous key.
    pub confidence: f32,
}

impl Key {
    /// For example "A minor".
    pub fn name(&self) -> String {
        let mode = if self.minor { "minor" } else { "major" };
        format!("{} {mode}", NOTE_NAMES[usize::from(self.tonic % 12)])
    }
}

/// `None` for an all-zero (silent) chroma.
pub(crate) fn estimate(chroma: &[f32; 12]) -> Option<Key> {
    if chroma.iter().all(|v| *v == 0.0) {
        return None;
    }
    let mut scored: Vec<(f32, u8, bool)> = Vec::with_capacity(24);
    for tonic in 0..12u8 {
        scored.push((correlation(chroma, &MAJOR_PROFILE, tonic), tonic, false));
        scored.push((correlation(chroma, &MINOR_PROFILE, tonic), tonic, true));
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (best, tonic, minor) = scored[0];
    let runner_up = scored[1].0;
    Some(Key {
        tonic,
        minor,
        confidence: (best - runner_up).max(0.0),
    })
}

/// Pearson correlation of the chroma with the profile rotated to `tonic`.
fn correlation(chroma: &[f32; 12], profile: &[f32; 12], tonic: u8) -> f32 {
    let rotated: Vec<f32> = (0..12)
        .map(|class| profile[(class + 12 - usize::from(tonic)) % 12])
        .collect();
    let mean_x = chroma.iter().sum::<f32>() / 12.0;
    let mean_y = rotated.iter().sum::<f32>() / 12.0;
    let (mut covariance, mut var_x, mut var_y) = (0.0, 0.0, 0.0);
    for (x, y) in chroma.iter().zip(&rotated) {
        covariance += (x - mean_x) * (y - mean_y);
        var_x += (x - mean_x) * (x - mean_x);
        var_y += (y - mean_y) * (y - mean_y);
    }
    if var_x <= 0.0 || var_y <= 0.0 {
        return 0.0;
    }
    covariance / (var_x * var_y).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectral::analyse_frames;
    use crate::test_signals::*;

    /// A scale with the tonic triad twice as loud as the other degrees.
    fn scale(frequencies: &[f32], triad: &[usize]) -> Vec<f32> {
        let parts: Vec<Vec<f32>> = frequencies
            .iter()
            .enumerate()
            .map(|(degree, hz)| {
                let amplitude = if triad.contains(&degree) { 0.1 } else { 0.05 };
                sine(*hz, amplitude, 4.0)
            })
            .collect();
        mix(&parts)
    }

    fn key_of(samples: &[f32]) -> Key {
        estimate(&analyse_frames(samples, RATE).chroma).unwrap()
    }

    #[test]
    fn c_major_scale_is_c_major() {
        let c_major = [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88];
        let key = key_of(&scale(&c_major, &[0, 2, 4]));
        assert_eq!(key.name(), "C major");
    }

    #[test]
    fn a_minor_scale_is_a_minor() {
        let a_minor = [220.00, 246.94, 261.63, 293.66, 329.63, 349.23, 392.00];
        let key = key_of(&scale(&a_minor, &[0, 2, 4]));
        assert_eq!(key.name(), "A minor");
    }

    #[test]
    fn transposition_moves_the_tonic() {
        let d_major = [293.66, 329.63, 369.99, 392.00, 440.00, 493.88, 554.37];
        let key = key_of(&scale(&d_major, &[0, 2, 4]));
        assert_eq!(key.name(), "D major");
    }

    #[test]
    fn silence_has_no_key() {
        assert_eq!(estimate(&[0.0; 12]), None);
    }
}
