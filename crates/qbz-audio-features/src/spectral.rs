//! One short-time Fourier transform pass over the input.

use std::f32::consts::PI;

use rustfft::num_complex::Complex;
use rustfft::FftPlanner;

/// Chroma uses bins between these frequencies (A1 to about D#8), and only
/// bins where one semitone spans at least [`CHROMA_MIN_BINS_PER_SEMITONE`]
/// bins: below that, a note leaks into the neighbouring pitch class.
const CHROMA_MIN_HZ: f32 = 55.0;
const CHROMA_MAX_HZ: f32 = 5_000.0;
const CHROMA_MIN_BINS_PER_SEMITONE: f32 = 1.5;
/// The chroma FFT is this many times longer than the main frame.
const CHROMA_FRAME_FACTOR: usize = 4;
const ROLLOFF_SHARE: f32 = 0.85;
/// Onset flux ignores magnitudes more than 60 dB below the frame peak.
/// Leakage tails ripple periodically even for a steady tone (the positive
/// and negative frequency images interfere), and the log compression would
/// turn that ripple into a fake beat.
const FLUX_FLOOR_RATIO: f32 = 1e-3;
/// Frames with less spectral energy than this are treated as silence.
const SILENT_FRAME_ENERGY: f32 = 1e-9;

pub(crate) struct FrameAnalysis {
    /// Half-wave rectified log-spectral flux, one value per hop.
    pub onset_envelope: Vec<f32>,
    pub frames_per_second: f32,
    pub mean_centroid_hz: f32,
    pub mean_rolloff_hz: f32,
    pub chroma: [f32; 12],
}

/// The power of two nearest to 46 ms (2048 samples at 44.1 and 48 kHz,
/// 4096 at 96 kHz), at least 512. The hop is a quarter of it.
fn frame_size(sample_rate: u32) -> usize {
    let target = (sample_rate as f32 * 0.046) as usize;
    let above = target.max(1).next_power_of_two();
    let below = above / 2;
    let nearest = if target - below < above - target { below } else { above };
    nearest.max(512)
}

fn hann(size: usize) -> Vec<f32> {
    (0..size)
        .map(|n| 0.5 - 0.5 * (2.0 * PI * n as f32 / size as f32).cos())
        .collect()
}

/// Pitch class (C = 0) per FFT bin, `None` outside the usable range.
fn pitch_classes(bins: usize, bin_hz: f32) -> Vec<Option<usize>> {
    let semitone_ratio = 2f32.powf(1.0 / 12.0) - 1.0;
    let resolution_floor = CHROMA_MIN_BINS_PER_SEMITONE * bin_hz / semitone_ratio;
    let min_hz = CHROMA_MIN_HZ.max(resolution_floor);
    (0..bins)
        .map(|bin| {
            let hz = bin as f32 * bin_hz;
            if !(min_hz..=CHROMA_MAX_HZ).contains(&hz) {
                return None;
            }
            let semitones_from_a4 = (12.0 * (hz / 440.0).log2()).round() as i32;
            Some((semitones_from_a4 + 9).rem_euclid(12) as usize)
        })
        .collect()
}

pub(crate) fn analyse_frames(samples: &[f32], sample_rate: u32) -> FrameAnalysis {
    let size = frame_size(sample_rate);
    let hop = size / 4;
    let bins = size / 2 + 1;
    let bin_hz = sample_rate as f32 / size as f32;
    let window = hann(size);
    let fft = FftPlanner::<f32>::new().plan_fft_forward(size);

    let mut buffer = vec![Complex::new(0.0, 0.0); size];
    let mut magnitudes = vec![0.0f32; bins];
    let mut previous_log = vec![0.0f32; bins];
    let mut onset_envelope = Vec::new();
    let (mut centroid_sum, mut rolloff_sum, mut sounding_frames) = (0.0f64, 0.0f64, 0usize);

    let mut start = 0;
    while start + size <= samples.len() {
        for (slot, (sample, weight)) in buffer
            .iter_mut()
            .zip(samples[start..start + size].iter().zip(&window))
        {
            *slot = Complex::new(sample * weight, 0.0);
        }
        fft.process(&mut buffer);
        for (magnitude, value) in magnitudes.iter_mut().zip(&buffer) {
            *magnitude = value.norm();
        }

        let peak = magnitudes.iter().fold(0.0f32, |m, v| m.max(*v));
        let floor = peak * FLUX_FLOOR_RATIO;
        let mut flux = 0.0;
        for (bin, magnitude) in magnitudes.iter().enumerate() {
            let compressed = (1.0 + 1_000.0 * magnitude.max(floor)).ln();
            flux += (compressed - previous_log[bin]).max(0.0);
            previous_log[bin] = compressed;
        }
        // The first frame has no predecessor, so its "flux" is the whole
        // spectrum, not an onset.
        onset_envelope.push(if start == 0 { 0.0 } else { flux });

        if let Some((centroid, rolloff)) = centroid_and_rolloff(&magnitudes, bin_hz) {
            centroid_sum += f64::from(centroid);
            rolloff_sum += f64::from(rolloff);
            sounding_frames += 1;
        }
        start += hop;
    }

    let mean = |sum: f64| {
        if sounding_frames == 0 {
            0.0
        } else {
            (sum / sounding_frames as f64) as f32
        }
    };
    FrameAnalysis {
        onset_envelope,
        frames_per_second: sample_rate as f32 / hop as f32,
        mean_centroid_hz: mean(centroid_sum),
        mean_rolloff_hz: mean(rolloff_sum),
        chroma: chroma(samples, sample_rate),
    }
}

/// Energy per pitch class from a longer FFT than the main pass, so that
/// neighbouring semitones fall into different bins.
fn chroma(samples: &[f32], sample_rate: u32) -> [f32; 12] {
    let size = frame_size(sample_rate) * CHROMA_FRAME_FACTOR;
    let hop = size / 2;
    let bins = size / 2 + 1;
    let classes = pitch_classes(bins, sample_rate as f32 / size as f32);
    let window = hann(size);
    let fft = FftPlanner::<f32>::new().plan_fft_forward(size);
    let mut buffer = vec![Complex::new(0.0, 0.0); size];
    let mut energy = [0.0f32; 12];
    let mut start = 0;
    while start + size <= samples.len() {
        for (slot, (sample, weight)) in buffer
            .iter_mut()
            .zip(samples[start..start + size].iter().zip(&window))
        {
            *slot = Complex::new(sample * weight, 0.0);
        }
        fft.process(&mut buffer);
        for (bin, value) in buffer[..bins].iter().enumerate() {
            if let Some(class) = classes[bin] {
                energy[class] += value.norm_sqr();
            }
        }
        start += hop;
    }
    normalized(energy)
}

/// `None` for a silent frame.
fn centroid_and_rolloff(magnitudes: &[f32], bin_hz: f32) -> Option<(f32, f32)> {
    let energy: f32 = magnitudes.iter().map(|m| m * m).sum();
    if energy < SILENT_FRAME_ENERGY {
        return None;
    }
    // Power weighting: a weak noise floor spread over many high bins (hiss,
    // dither) moves the centroid far less than with magnitude weighting.
    let weighted: f32 = magnitudes
        .iter()
        .enumerate()
        .map(|(bin, m)| bin as f32 * bin_hz * m * m)
        .sum();
    let mut cumulative = 0.0;
    let mut rolloff_bin = magnitudes.len() - 1;
    for (bin, m) in magnitudes.iter().enumerate() {
        cumulative += m * m;
        if cumulative >= ROLLOFF_SHARE * energy {
            rolloff_bin = bin;
            break;
        }
    }
    Some((weighted / energy, rolloff_bin as f32 * bin_hz))
}

fn normalized(values: [f32; 12]) -> [f32; 12] {
    let total: f32 = values.iter().sum();
    if !(total > 0.0) {
        return [0.0; 12];
    }
    values.map(|v| v / total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signals::*;

    fn strongest(chroma: &[f32; 12]) -> usize {
        chroma
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(class, _)| class)
            .unwrap()
    }

    #[test]
    fn a440_peaks_at_pitch_class_a() {
        let frames = analyse_frames(&sine(440.0, 0.5, 3.0), RATE);
        assert_eq!(strongest(&frames.chroma), 9);
        assert!(frames.chroma[9] > 0.8, "{:?}", frames.chroma);
    }

    #[test]
    fn octaves_share_a_pitch_class() {
        let low = analyse_frames(&sine(261.63, 0.5, 3.0), RATE);
        let high = analyse_frames(&sine(1_046.5, 0.5, 3.0), RATE);
        assert_eq!(strongest(&low.chroma), 0);
        assert_eq!(strongest(&high.chroma), 0);
    }

    #[test]
    fn neighbouring_semitones_stay_apart_in_the_chroma() {
        // D4 and C#4 are 17 Hz apart: wider than one main-pass bin (21.5 Hz)
        // would separate, so this checks the longer chroma FFT.
        let frames = analyse_frames(&sine(293.66, 0.5, 3.0), RATE);
        assert_eq!(strongest(&frames.chroma), 2);
        assert!(frames.chroma[1] < 0.05, "{:?}", frames.chroma);
    }

    #[test]
    fn frame_size_scales_with_the_sample_rate() {
        assert_eq!(frame_size(44_100), 2_048);
        assert_eq!(frame_size(48_000), 2_048);
        assert_eq!(frame_size(96_000), 4_096);
        assert_eq!(frame_size(192_000), 8_192);
        assert_eq!(frame_size(8_000), 512);
    }

    #[test]
    fn onsets_follow_the_clicks() {
        let frames = analyse_frames(&click_track(120.0, 4.0), RATE);
        let mean: f32 = frames.onset_envelope.iter().sum::<f32>() / frames.onset_envelope.len() as f32;
        let peaks = frames
            .onset_envelope
            .windows(3)
            .filter(|w| w[1] > w[0] && w[1] >= w[2] && w[1] > 3.0 * mean)
            .count();
        assert!((7..=9).contains(&peaks), "{peaks} peaks");
    }
}
