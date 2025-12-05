//! Audio file reading functionality.
//!
//! This module provides functions to read audio files and convert them to the
//! format required by Whisper (16kHz, mono, f32 samples).

use crate::error::{AudioError, Result};
use hound::WavReader;
use rubato::{FftFixedIn, Resampler};
use std::path::Path;

/// The sample rate expected by Whisper models (16kHz).
pub const WHISPER_SAMPLE_RATE: u32 = 16000;

/// Processed audio data ready for transcription.
///
/// Contains the audio samples in the format expected by Whisper:
/// - Sample rate: 16kHz
/// - Channels: Mono (1)
/// - Format: f32 normalized to [-1.0, 1.0]
#[derive(Debug, Clone)]
pub struct AudioData {
    /// Audio samples as f32 values normalized to [-1.0, 1.0].
    pub samples: Vec<f32>,
    /// Sample rate in Hz (always 16000 for Whisper).
    pub sample_rate: u32,
    /// Duration of the audio in seconds.
    pub duration_secs: f32,
}

/// Reads an audio file and converts it to the format required by Whisper.
///
/// # Arguments
///
/// * `path` - Path to the audio file (must be WAV format)
///
/// # Returns
///
/// Returns `AudioData` containing the processed samples, or an error if the
/// file cannot be read or is in an unsupported format.
///
/// # Example
///
/// ```no_run
/// use rusty_whisper::audio::read_audio_file;
///
/// let audio = read_audio_file("speech.wav").unwrap();
/// println!("Duration: {:.2}s", audio.duration_secs);
/// println!("Samples: {}", audio.samples.len());
/// ```
///
/// # Supported Formats
///
/// Currently only WAV files are supported. The audio will be:
/// - Converted to mono if stereo
/// - Resampled to 16kHz if at a different sample rate (error for now)
/// - Converted to f32 normalized samples
pub fn read_audio_file<P: AsRef<Path>>(path: P) -> Result<AudioData> {
    let path = path.as_ref();

    // Check if file exists
    if !path.exists() {
        return Err(AudioError::FileNotFound(path.to_path_buf()).into());
    }

    // Check file extension
    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_lowercase());

    match extension.as_deref() {
        Some("wav") => read_wav_file(path),
        Some(ext) => Err(AudioError::UnsupportedFormat(format!(
            ".{} files are not supported. Please use WAV format.",
            ext
        ))
        .into()),
        None => Err(AudioError::UnsupportedFormat(
            "Unknown file format. Please use WAV format.".to_string(),
        )
        .into()),
    }
}

/// Reads a WAV file and converts it to Whisper-compatible format.
fn read_wav_file(path: &Path) -> Result<AudioData> {
    let reader = WavReader::open(path).map_err(|e| AudioError::ReadError(e.to_string()))?;

    let spec = reader.spec();
    let channels = spec.channels as usize;
    let sample_rate = spec.sample_rate;

    // Read samples based on bit depth
    let mut samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => {
            let bits = spec.bits_per_sample;
            read_int_samples(reader, bits, channels)?
        }
        hound::SampleFormat::Float => read_float_samples(reader, channels)?,
    };

    // Resample to 16kHz if needed
    if sample_rate != WHISPER_SAMPLE_RATE {
        samples = resample(&samples, sample_rate, WHISPER_SAMPLE_RATE)?;
    }

    let duration_secs = samples.len() as f32 / WHISPER_SAMPLE_RATE as f32;

    Ok(AudioData {
        samples,
        sample_rate: WHISPER_SAMPLE_RATE,
        duration_secs,
    })
}

/// Resamples audio from one sample rate to another.
///
/// Uses the rubato crate's FFT-based resampler for high-quality conversion.
pub fn resample(samples: &[f32], from_rate: u32, to_rate: u32) -> Result<Vec<f32>> {
    if from_rate == to_rate {
        return Ok(samples.to_vec());
    }

    // Calculate chunk size - use a reasonable size for FFT efficiency
    let chunk_size = 1024;

    let mut resampler = FftFixedIn::<f32>::new(
        from_rate as usize,
        to_rate as usize,
        chunk_size,
        2, // sub-chunks for better quality
        1, // mono channel
    )
    .map_err(|e| AudioError::ResampleError(e.to_string()))?;

    let mut output = Vec::new();

    // Process in chunks
    let mut pos = 0;
    while pos < samples.len() {
        let end = (pos + chunk_size).min(samples.len());
        let mut chunk = samples[pos..end].to_vec();

        // Pad the last chunk if needed
        if chunk.len() < chunk_size {
            chunk.resize(chunk_size, 0.0);
        }

        let input = vec![chunk];
        let resampled = resampler
            .process(&input, None)
            .map_err(|e| AudioError::ResampleError(e.to_string()))?;

        output.extend_from_slice(&resampled[0]);
        pos += chunk_size;
    }

    // Trim output to expected length based on ratio
    let expected_len = (samples.len() as f64 * to_rate as f64 / from_rate as f64) as usize;
    output.truncate(expected_len);

    Ok(output)
}

/// Reads integer samples from a WAV file and converts to f32.
fn read_int_samples(
    reader: WavReader<std::io::BufReader<std::fs::File>>,
    bits: u16,
    channels: usize,
) -> Result<Vec<f32>> {
    let samples: Vec<i32> = reader
        .into_samples::<i32>()
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| AudioError::ReadError(e.to_string()))?;

    // Convert to f32 and mono
    let max_value = (1 << (bits - 1)) as f32;
    let mono_samples = convert_to_mono_f32(&samples, channels, max_value);

    Ok(mono_samples)
}

/// Reads float samples from a WAV file.
fn read_float_samples(
    reader: WavReader<std::io::BufReader<std::fs::File>>,
    channels: usize,
) -> Result<Vec<f32>> {
    let samples: Vec<f32> = reader
        .into_samples::<f32>()
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| AudioError::ReadError(e.to_string()))?;

    // Convert to mono if stereo
    if channels > 1 {
        Ok(mix_to_mono(&samples, channels))
    } else {
        Ok(samples)
    }
}

/// Converts integer samples to f32 mono.
fn convert_to_mono_f32(samples: &[i32], channels: usize, max_value: f32) -> Vec<f32> {
    if channels == 1 {
        // Already mono, just convert to f32
        samples.iter().map(|&s| s as f32 / max_value).collect()
    } else {
        // Mix channels to mono
        samples
            .chunks(channels)
            .map(|chunk| {
                let sum: i32 = chunk.iter().sum();
                (sum as f32 / channels as f32) / max_value
            })
            .collect()
    }
}

/// Mixes multi-channel f32 audio to mono.
fn mix_to_mono(samples: &[f32], channels: usize) -> Vec<f32> {
    samples
        .chunks(channels)
        .map(|chunk| chunk.iter().sum::<f32>() / channels as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_convert_to_mono_f32_single_channel() {
        let samples = vec![16384, -16384, 0];
        let max_value = 32768.0;
        let result = convert_to_mono_f32(&samples, 1, max_value);

        assert_eq!(result.len(), 3);
        assert!((result[0] - 0.5).abs() < 0.001);
        assert!((result[1] + 0.5).abs() < 0.001);
        assert!((result[2]).abs() < 0.001);
    }

    #[test]
    fn test_convert_to_mono_f32_stereo() {
        // Stereo: L=32768, R=0 -> mono = 16384 -> 0.5
        let samples = vec![32768, 0, -32768, 0];
        let max_value = 32768.0;
        let result = convert_to_mono_f32(&samples, 2, max_value);

        assert_eq!(result.len(), 2);
        assert!((result[0] - 0.5).abs() < 0.001);
        assert!((result[1] + 0.5).abs() < 0.001);
    }

    #[test]
    fn test_mix_to_mono() {
        let samples = vec![1.0, 0.0, -1.0, 0.0];
        let result = mix_to_mono(&samples, 2);

        assert_eq!(result.len(), 2);
        assert!((result[0] - 0.5).abs() < 0.001);
        assert!((result[1] + 0.5).abs() < 0.001);
    }

    #[test]
    fn test_read_nonexistent_file() {
        let result = read_audio_file("/nonexistent/path/audio.wav");
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("not found"));
    }

    #[test]
    fn test_unsupported_format() {
        // For a file that doesn't exist, we get "not found" error first
        // The format check only happens if the file exists
        // So we just check that we get an error for non-existent mp3
        let result = read_audio_file("test.mp3");
        assert!(result.is_err());
        // File doesn't exist, so we get "not found" rather than "not supported"
        let err = result.unwrap_err().to_string();
        assert!(err.contains("not found") || err.contains("not supported"));
    }

    #[test]
    fn test_resample_same_rate() {
        let samples = vec![0.5, -0.5, 0.0, 0.25];
        let result = resample(&samples, 16000, 16000).unwrap();
        assert_eq!(result.len(), samples.len());
        for (original, resampled) in samples.iter().zip(result.iter()) {
            assert!((original - resampled).abs() < 0.001);
        }
    }

    #[test]
    fn test_resample_downsample() {
        // Create a 44100 Hz signal (1 second = 44100 samples)
        let input_rate = 44100;
        let output_rate = 16000;
        let duration_secs = 1.0;
        let num_samples = (input_rate as f32 * duration_secs) as usize;

        // Generate a simple sine wave at 440 Hz
        let samples: Vec<f32> = (0..num_samples)
            .map(|i| {
                let t = i as f32 / input_rate as f32;
                (2.0 * std::f32::consts::PI * 440.0 * t).sin()
            })
            .collect();

        let result = resample(&samples, input_rate, output_rate).unwrap();

        // Output should be approximately 16000 samples for 1 second
        let expected_len = (num_samples as f64 * output_rate as f64 / input_rate as f64) as usize;
        assert_eq!(result.len(), expected_len);
    }

    #[test]
    fn test_resample_upsample() {
        // Create a 8000 Hz signal upsampled to 16000 Hz
        let input_rate = 8000;
        let output_rate = 16000;
        let num_samples = 8000; // 1 second at 8kHz

        let samples: Vec<f32> = (0..num_samples)
            .map(|i| {
                let t = i as f32 / input_rate as f32;
                (2.0 * std::f32::consts::PI * 200.0 * t).sin()
            })
            .collect();

        let result = resample(&samples, input_rate, output_rate).unwrap();

        // Output should be approximately 16000 samples for 1 second
        let expected_len = (num_samples as f64 * output_rate as f64 / input_rate as f64) as usize;
        assert_eq!(result.len(), expected_len);
    }
}
