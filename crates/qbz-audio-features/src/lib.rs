//! Content features of one track, for recommendations.
//!
//! [`analyze`] takes mono samples; [`decode::decode_excerpt`] produces them
//! from a file. The features stay on the device. Bump [`FEATURES_VERSION`]
//! when a computation changes, so stored rows are recomputed.

pub mod decode;
mod key;
mod spectral;
mod tempo;

pub use key::Key;

pub const FEATURES_VERSION: u32 = 1;
/// Shorter input gives no features: tempo and loudness need some seconds.
pub const MIN_ANALYSIS_SECS: f32 = 5.0;

#[derive(Debug, Clone, PartialEq)]
pub struct AudioFeatures {
    pub version: u32,
    pub analysed_secs: f32,
    /// `None` when no beat period stands out.
    pub bpm: Option<f32>,
    /// 0.0..=1.0, how much the chosen beat period stands out.
    pub tempo_confidence: f32,
    /// Integrated loudness (EBU R 128). `None` for digital silence.
    pub loudness_lufs: Option<f32>,
    /// Loudness range in LU (EBU R 128 LRA).
    pub loudness_range_lu: Option<f32>,
    pub rms_dbfs: f32,
    /// Mean power-weighted spectral centroid ("brightness").
    pub spectral_centroid_hz: f32,
    /// Mean frequency below which 85 % of the spectral energy lies.
    pub spectral_rolloff_hz: f32,
    /// Sign changes per sample, 0.0..=1.0 (noisiness).
    pub zero_crossing_rate: f32,
    /// Energy per pitch class, C first, summing to 1.0 (all 0.0 if silent).
    pub chroma: [f32; 12],
    pub key: Option<Key>,
}

/// `None` when the input is shorter than [`MIN_ANALYSIS_SECS`] or the
/// sample rate is 0.
pub fn analyze(samples: &[f32], sample_rate: u32) -> Option<AudioFeatures> {
    if sample_rate == 0 {
        return None;
    }
    let analysed_secs = samples.len() as f32 / sample_rate as f32;
    if analysed_secs < MIN_ANALYSIS_SECS {
        return None;
    }
    let frames = spectral::analyse_frames(samples, sample_rate);
    let tempo = tempo::estimate(&frames.onset_envelope, frames.frames_per_second);
    let (loudness_lufs, loudness_range_lu) = loudness(samples, sample_rate);
    Some(AudioFeatures {
        version: FEATURES_VERSION,
        analysed_secs,
        bpm: tempo.map(|t| t.bpm),
        tempo_confidence: tempo.map(|t| t.confidence).unwrap_or(0.0),
        loudness_lufs,
        loudness_range_lu,
        rms_dbfs: rms_dbfs(samples),
        spectral_centroid_hz: frames.mean_centroid_hz,
        spectral_rolloff_hz: frames.mean_rolloff_hz,
        zero_crossing_rate: zero_crossing_rate(samples),
        key: key::estimate(&frames.chroma),
        chroma: frames.chroma,
    })
}

fn loudness(samples: &[f32], sample_rate: u32) -> (Option<f32>, Option<f32>) {
    use ebur128::{EbuR128, Mode};
    let Ok(mut meter) = EbuR128::new(1, sample_rate, Mode::I | Mode::LRA) else {
        return (None, None);
    };
    if meter.add_frames_f32(samples).is_err() {
        return (None, None);
    }
    let finite = |value: Result<f64, ebur128::Error>| {
        value.ok().filter(|v| v.is_finite()).map(|v| v as f32)
    };
    (finite(meter.loudness_global()), finite(meter.loudness_range()))
}

fn rms_dbfs(samples: &[f32]) -> f32 {
    let mean_square =
        samples.iter().map(|s| f64::from(*s) * f64::from(*s)).sum::<f64>() / samples.len() as f64;
    if mean_square <= 0.0 {
        return f32::NEG_INFINITY;
    }
    (10.0 * mean_square.log10()) as f32
}

fn zero_crossing_rate(samples: &[f32]) -> f32 {
    let crossings = samples
        .windows(2)
        .filter(|pair| (pair[0] >= 0.0) != (pair[1] >= 0.0))
        .count();
    crossings as f32 / (samples.len() - 1) as f32
}

#[cfg(test)]
pub(crate) mod test_signals {
    pub const RATE: u32 = 44_100;

    /// Phase in f64: in f32 the phase of late samples loses precision and
    /// the jitter adds broadband noise to the "pure" tone.
    pub fn sine(frequency: f32, amplitude: f32, seconds: f32) -> Vec<f32> {
        let count = (seconds * RATE as f32) as usize;
        let step = 2.0 * std::f64::consts::PI * f64::from(frequency) / f64::from(RATE);
        (0..count)
            .map(|n| amplitude * (step * n as f64).sin() as f32)
            .collect()
    }

    pub fn mix(parts: &[Vec<f32>]) -> Vec<f32> {
        let len = parts.iter().map(Vec::len).min().unwrap_or(0);
        (0..len).map(|n| parts.iter().map(|p| p[n]).sum()).collect()
    }

    /// Short decaying noise bursts at `bpm`.
    pub fn click_track(bpm: f32, seconds: f32) -> Vec<f32> {
        let count = (seconds * RATE as f32) as usize;
        let period = (60.0 / bpm * RATE as f32) as usize;
        let click = (0.01 * RATE as f32) as usize;
        let mut state: u32 = 12_345;
        let mut samples = vec![0.0; count];
        for start in (0..count).step_by(period) {
            for offset in 0..click.min(count - start) {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
                let decay = 1.0 - offset as f32 / click as f32;
                samples[start + offset] = 0.8 * noise * decay;
            }
        }
        samples
    }
}

#[cfg(test)]
mod tests {
    use super::test_signals::*;
    use super::*;

    #[test]
    fn short_input_and_zero_rate_give_none() {
        assert!(analyze(&sine(440.0, 0.5, 2.0), RATE).is_none());
        assert!(analyze(&sine(440.0, 0.5, 10.0), 0).is_none());
    }

    #[test]
    fn loudness_of_a_calibrated_sine() {
        // A 1 kHz sine with 0.1 peak (-20 dBFS) measures -23.0 LUFS (EBU Tech 3341).
        let features = analyze(&sine(1_000.0, 0.1, 10.0), RATE).unwrap();
        let lufs = features.loudness_lufs.unwrap();
        assert!((lufs + 23.0).abs() < 0.5, "{lufs}");
        assert!((features.rms_dbfs + 23.01).abs() < 0.1, "{}", features.rms_dbfs);
    }

    #[test]
    fn silence_has_no_loudness_and_no_key() {
        let features = analyze(&vec![0.0; RATE as usize * 6], RATE).unwrap();
        assert_eq!(features.loudness_lufs, None);
        assert_eq!(features.key, None);
        assert_eq!(features.chroma, [0.0; 12]);
    }

    #[test]
    fn centroid_and_zero_crossings_of_a_sine() {
        let features = analyze(&sine(1_000.0, 0.5, 6.0), RATE).unwrap();
        assert!((features.spectral_centroid_hz - 1_000.0).abs() < 50.0, "{}", features.spectral_centroid_hz);
        let expected_zcr = 2.0 * 1_000.0 / RATE as f32;
        assert!((features.zero_crossing_rate - expected_zcr).abs() < 0.001);
    }

    #[test]
    fn brighter_sound_has_a_higher_centroid() {
        let dark = analyze(&sine(200.0, 0.5, 6.0), RATE).unwrap();
        let bright = analyze(&sine(5_000.0, 0.5, 6.0), RATE).unwrap();
        assert!(bright.spectral_centroid_hz > dark.spectral_centroid_hz * 5.0);
        assert!(bright.spectral_rolloff_hz > dark.spectral_rolloff_hz);
    }

    #[test]
    fn click_track_tempo_is_found() {
        let features = analyze(&click_track(120.0, 20.0), RATE).unwrap();
        let bpm = features.bpm.unwrap();
        assert!((bpm - 120.0).abs() <= 1.0, "{bpm}");
    }

    /// Run with `--ignored --nocapture` to see the cost of one 90 s excerpt.
    #[test]
    #[ignore]
    fn benchmark_ninety_seconds() {
        let samples = mix(&[click_track(128.0, 90.0), sine(220.0, 0.2, 90.0), sine(3_000.0, 0.05, 90.0)]);
        let start = std::time::Instant::now();
        let features = analyze(&samples, RATE).unwrap();
        println!("90 s excerpt analysed in {:?}: {features:?}", start.elapsed());
    }
}
