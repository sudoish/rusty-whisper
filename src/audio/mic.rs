//! Microphone recording functionality.
//!
//! This module provides functions to record audio from the system's default
//! input device and convert it to the format required by Whisper.

use crate::audio::file::resample;
use crate::audio::WHISPER_SAMPLE_RATE;
use crate::error::{AudioError, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use super::AudioData;

/// Configuration for microphone recording.
#[derive(Debug, Clone)]
pub struct RecordingConfig {
    /// Maximum recording duration in seconds (None for unlimited).
    pub max_duration_secs: Option<f32>,
}

impl Default for RecordingConfig {
    fn default() -> Self {
        Self {
            max_duration_secs: None,
        }
    }
}

impl RecordingConfig {
    /// Create a new recording configuration with a maximum duration.
    pub fn with_max_duration(mut self, seconds: f32) -> Self {
        self.max_duration_secs = Some(seconds);
        self
    }
}

/// Records audio from the default input device until stopped.
///
/// # Arguments
///
/// * `stop_signal` - An atomic boolean that, when set to true, stops recording
/// * `config` - Recording configuration options
///
/// # Returns
///
/// Returns `AudioData` containing the recorded samples, or an error if recording fails.
///
/// # Example
///
/// ```no_run
/// use rusty_whisper::audio::mic::{record_from_mic, RecordingConfig};
/// use std::sync::atomic::{AtomicBool, Ordering};
/// use std::sync::Arc;
///
/// let stop_signal = Arc::new(AtomicBool::new(false));
/// let config = RecordingConfig::default().with_max_duration(10.0);
///
/// // In another thread, set stop_signal to true to stop recording
/// let audio = record_from_mic(stop_signal, config).unwrap();
/// println!("Recorded {:.2}s of audio", audio.duration_secs);
/// ```
pub fn record_from_mic(stop_signal: Arc<AtomicBool>, config: RecordingConfig) -> Result<AudioData> {
    // Get the default host
    let host = cpal::default_host();

    // Get the default input device
    let device = host
        .default_input_device()
        .ok_or(AudioError::NoInputDevice)?;

    // Get the default input config
    let supported_config = device
        .default_input_config()
        .map_err(|e| AudioError::DeviceConfig(e.to_string()))?;

    let sample_rate = supported_config.sample_rate().0;
    let channels = supported_config.channels() as usize;
    let sample_format = supported_config.sample_format();

    // Buffer to collect samples
    let samples: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::new()));
    let samples_clone = Arc::clone(&samples);

    // Error flag for the callback
    let error_flag: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let error_flag_clone = Arc::clone(&error_flag);

    // Calculate max samples if duration is set
    let max_samples = config
        .max_duration_secs
        .map(|d| (d * sample_rate as f32) as usize * channels);

    let stop_signal_clone = Arc::clone(&stop_signal);

    // Build the input stream based on sample format
    let stream = match sample_format {
        SampleFormat::F32 => build_input_stream::<f32>(
            &device,
            &supported_config.into(),
            samples_clone,
            error_flag_clone,
            channels,
            max_samples,
            stop_signal_clone,
        )?,
        SampleFormat::I16 => build_input_stream::<i16>(
            &device,
            &supported_config.into(),
            samples_clone,
            error_flag_clone,
            channels,
            max_samples,
            stop_signal_clone,
        )?,
        SampleFormat::U16 => build_input_stream::<u16>(
            &device,
            &supported_config.into(),
            samples_clone,
            error_flag_clone,
            channels,
            max_samples,
            stop_signal_clone,
        )?,
        format => {
            return Err(AudioError::UnsupportedFormat(format!("Sample format {:?}", format)).into())
        }
    };

    // Start recording
    stream
        .play()
        .map_err(|e| AudioError::StreamStart(e.to_string()))?;

    // Wait until stop signal is set
    while !stop_signal.load(Ordering::Relaxed) {
        std::thread::sleep(std::time::Duration::from_millis(50));

        // Check for errors
        if let Some(err) = error_flag.lock().unwrap().take() {
            return Err(AudioError::RecordingInterrupted(err).into());
        }

        // Check if max duration reached
        if let Some(max) = max_samples {
            let current_len = samples.lock().unwrap().len();
            if current_len >= max / channels {
                break;
            }
        }
    }

    // Stop the stream
    drop(stream);

    // Get recorded samples
    let recorded_samples = samples.lock().unwrap().clone();

    if recorded_samples.is_empty() {
        return Err(AudioError::RecordingInterrupted("No audio recorded".to_string()).into());
    }

    // Resample to 16kHz if needed
    let final_samples = if sample_rate != WHISPER_SAMPLE_RATE {
        resample(&recorded_samples, sample_rate, WHISPER_SAMPLE_RATE)?
    } else {
        recorded_samples
    };

    let duration_secs = final_samples.len() as f32 / WHISPER_SAMPLE_RATE as f32;

    Ok(AudioData {
        samples: final_samples,
        sample_rate: WHISPER_SAMPLE_RATE,
        duration_secs,
    })
}

/// Builds an input stream for the given sample type.
fn build_input_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    samples: Arc<Mutex<Vec<f32>>>,
    error_flag: Arc<Mutex<Option<String>>>,
    channels: usize,
    max_samples: Option<usize>,
    stop_signal: Arc<AtomicBool>,
) -> Result<cpal::Stream>
where
    T: Sample + cpal::SizedSample + 'static,
    f32: FromSample<T>,
{
    let stream = device
        .build_input_stream(
            config,
            move |data: &[T], _: &cpal::InputCallbackInfo| {
                // Check if we should stop
                if stop_signal.load(Ordering::Relaxed) {
                    return;
                }

                let mut samples_guard = samples.lock().unwrap();

                // Check max samples
                if let Some(max) = max_samples {
                    if samples_guard.len() >= max / channels {
                        return;
                    }
                }

                // Convert to f32 and mix to mono
                if channels == 1 {
                    for &sample in data {
                        samples_guard.push(sample.to_float_sample().to_sample());
                    }
                } else {
                    // Mix to mono by averaging channels
                    for chunk in data.chunks(channels) {
                        let sum: f32 = chunk
                            .iter()
                            .map(|&s| s.to_float_sample().to_sample::<f32>())
                            .sum();
                        samples_guard.push(sum / channels as f32);
                    }
                }
            },
            move |err| {
                *error_flag.lock().unwrap() = Some(err.to_string());
            },
            None, // No timeout
        )
        .map_err(|e| AudioError::StreamBuild(e.to_string()))?;

    Ok(stream)
}

/// Returns information about the default input device.
pub fn get_input_device_info() -> Result<InputDeviceInfo> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or(AudioError::NoInputDevice)?;

    let name = device
        .name()
        .unwrap_or_else(|_| "Unknown device".to_string());

    let config = device
        .default_input_config()
        .map_err(|e| AudioError::DeviceConfig(e.to_string()))?;

    Ok(InputDeviceInfo {
        name,
        sample_rate: config.sample_rate().0,
        channels: config.channels(),
        sample_format: format!("{:?}", config.sample_format()),
    })
}

/// Information about an audio input device.
#[derive(Debug, Clone)]
pub struct InputDeviceInfo {
    /// Device name.
    pub name: String,
    /// Default sample rate in Hz.
    pub sample_rate: u32,
    /// Number of channels.
    pub channels: u16,
    /// Sample format (e.g., "F32", "I16").
    pub sample_format: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_recording_config_default() {
        let config = RecordingConfig::default();
        assert!(config.max_duration_secs.is_none());
    }

    #[test]
    fn test_recording_config_with_duration() {
        let config = RecordingConfig::default().with_max_duration(5.0);
        assert_eq!(config.max_duration_secs, Some(5.0));
    }

    // Note: Testing actual microphone recording requires hardware
    // and is better suited for integration tests
}
