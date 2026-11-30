//! Decode the middle of an audio file to mono samples for [`crate::analyze`].

use std::fs::File;
use std::path::Path;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error;
use symphonia::core::formats::{FormatOptions, SeekMode, SeekTo};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use symphonia::core::units::Time;

/// Default excerpt: long enough for stable tempo and loudness, short
/// enough to keep the analysis cheap.
pub const DEFAULT_EXCERPT_SECS: f32 = 90.0;

/// Mono samples (channel mean) and their sample rate.
#[derive(Debug)]
pub struct Excerpt {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// Decode up to `max_secs` from the middle of the file. When the length is
/// unknown or seeking fails, decoding starts at the beginning.
pub fn decode_excerpt(path: &Path, max_secs: f32) -> Result<Excerpt, String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(extension) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(extension);
    }
    let probed = symphonia::default::get_probe()
        .format(&hint, stream, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| format!("probe {}: {e}", path.display()))?;
    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| format!("no audio track in {}", path.display()))?;
    let track_id = track.id;
    let params = track.codec_params.clone();
    let sample_rate = params
        .sample_rate
        .ok_or_else(|| format!("unknown sample rate in {}", path.display()))?;
    let mut decoder = symphonia::default::get_codecs()
        .make(&params, &DecoderOptions::default())
        .map_err(|e| format!("no decoder for {}: {e}", path.display()))?;

    let total_secs = params.n_frames.map(|frames| frames as f64 / f64::from(sample_rate));
    if let Some(start) = total_secs.map(|total| ((total - f64::from(max_secs)) / 2.0).max(0.0)) {
        let target = SeekTo::Time {
            time: Time::from(start),
            track_id: Some(track_id),
        };
        if format.seek(SeekMode::Coarse, target).is_ok() {
            decoder.reset();
        }
    }

    let wanted = (max_secs * sample_rate as f32) as usize;
    let mut samples = Vec::with_capacity(wanted);
    while samples.len() < wanted {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(Error::ResetRequired) => break,
            Err(e) => return Err(format!("read {}: {e}", path.display())),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(Error::DecodeError(e)) => {
                log::debug!("[audio-features] skipped a bad packet in {}: {e}", path.display());
                continue;
            }
            Err(e) => return Err(format!("decode {}: {e}", path.display())),
        };
        let spec = *decoded.spec();
        let channels = spec.channels.count().max(1);
        let mut buffer = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        buffer.copy_interleaved_ref(decoded);
        for frame in buffer.samples().chunks(channels) {
            samples.push(frame.iter().sum::<f32>() / channels as f32);
        }
    }
    samples.truncate(wanted);
    Ok(Excerpt {
        samples,
        sample_rate,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// 16-bit PCM WAV with a left channel tone and a silent right channel.
    fn write_stereo_wav(path: &Path, rate: u32, seconds: u32, hz: f32) {
        let frames = rate * seconds;
        let data_len = frames * 4;
        let mut bytes = Vec::with_capacity(44 + data_len as usize);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&(rate * 4).to_le_bytes());
        bytes.extend_from_slice(&4u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        for n in 0..frames {
            let phase = 2.0 * std::f32::consts::PI * hz * n as f32 / rate as f32;
            let left = (phase.sin() * 0.5 * i16::MAX as f32) as i16;
            bytes.extend_from_slice(&left.to_le_bytes());
            bytes.extend_from_slice(&0i16.to_le_bytes());
        }
        File::create(path).unwrap().write_all(&bytes).unwrap();
    }

    #[test]
    fn decodes_a_mono_excerpt_of_the_requested_length() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tone.wav");
        write_stereo_wav(&path, 22_050, 20, 440.0);
        let excerpt = decode_excerpt(&path, 6.0).unwrap();
        assert_eq!(excerpt.sample_rate, 22_050);
        assert_eq!(excerpt.samples.len(), 6 * 22_050);
        // The right channel is silent, so the mono mix peaks near 0.25.
        let peak = excerpt.samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        assert!((peak - 0.25).abs() < 0.01, "{peak}");
    }

    #[test]
    fn a_file_shorter_than_the_excerpt_is_decoded_whole() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("short.wav");
        write_stereo_wav(&path, 8_000, 3, 440.0);
        let excerpt = decode_excerpt(&path, 90.0).unwrap();
        assert_eq!(excerpt.samples.len(), 3 * 8_000);
    }

    #[test]
    fn decoded_file_runs_through_the_analysis() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a440.wav");
        write_stereo_wav(&path, 44_100, 12, 440.0);
        let excerpt = decode_excerpt(&path, 8.0).unwrap();
        let features = crate::analyze(&excerpt.samples, excerpt.sample_rate).unwrap();
        let strongest = features
            .chroma
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(class, _)| class);
        assert_eq!(strongest, Some(9));
    }

    /// The L2 playback cache stores `{track_id}.audio` without a format
    /// extension, so the format must be detected from the content.
    #[test]
    fn a_cache_file_without_a_format_extension_is_detected_by_content() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("123456.audio");
        write_stereo_wav(&path, 22_050, 8, 440.0);
        let excerpt = decode_excerpt(&path, 6.0).unwrap();
        assert_eq!(excerpt.sample_rate, 22_050);
        assert_eq!(excerpt.samples.len(), 6 * 22_050);
    }

    #[test]
    fn a_missing_file_is_an_error() {
        assert!(decode_excerpt(Path::new("/nonexistent/file.flac"), 10.0).is_err());
    }
}
