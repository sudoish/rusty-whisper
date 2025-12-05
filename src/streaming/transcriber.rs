//! Streaming transcription implementation.
//!
//! Provides real-time transcription by processing audio in chunks.

use crate::audio::WHISPER_SAMPLE_RATE;
use crate::error::{AudioError, Result};
use crate::output::OutputHandler;
use crate::stt::{Segment, Transcriber};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};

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

/// Configuration for streaming transcription.
#[derive(Debug, Clone)]
pub struct StreamingConfig {
    /// Chunk duration in seconds (how often to transcribe).
    pub chunk_duration_secs: f32,
    /// Overlap between chunks in seconds (to avoid cutting words).
    pub overlap_secs: f32,
    /// Minimum audio duration before first transcription.
    pub min_audio_secs: f32,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            chunk_duration_secs: 3.0,
            overlap_secs: 0.2,
            min_audio_secs: 1.0,
        }
    }
}

impl StreamingConfig {
    /// Creates a new streaming configuration.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the chunk duration in seconds.
    pub fn with_chunk_duration(mut self, secs: f32) -> Self {
        self.chunk_duration_secs = secs;
        self
    }

    /// Sets the overlap duration in seconds.
    pub fn with_overlap(mut self, secs: f32) -> Self {
        self.overlap_secs = secs;
        self
    }

    /// Sets the minimum audio duration before transcription starts.
    pub fn with_min_audio(mut self, secs: f32) -> Self {
        self.min_audio_secs = secs;
        self
    }
}

/// Message sent from the recording thread.
enum RecordingMessage {
    /// Recording has stopped.
    Stopped,
    /// An error occurred.
    Error(String),
}

/// Performs streaming transcription from the microphone.
///
/// Records audio continuously, transcribes chunks as they become available,
/// and sends results to the output handler in real-time.
///
/// # Arguments
///
/// * `transcriber` - The transcriber to use for speech-to-text
/// * `handler` - The output handler to receive transcription results
/// * `stop_signal` - Set to true to stop recording
/// * `config` - Streaming configuration options
///
/// # Returns
///
/// Returns the total duration of audio processed, or an error.
pub fn stream_transcribe<T, H>(
    transcriber: &T,
    handler: &mut H,
    stop_signal: Arc<AtomicBool>,
    config: StreamingConfig,
) -> Result<f32>
where
    T: Transcriber,
    H: OutputHandler,
{
    // Get the default host and input device
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or(AudioError::NoInputDevice)?;

    let supported_config = device
        .default_input_config()
        .map_err(|e| AudioError::DeviceConfig(e.to_string()))?;

    let device_sample_rate = supported_config.sample_rate().0;
    let channels = supported_config.channels() as usize;
    let sample_format = supported_config.sample_format();

    // Calculate buffer sizes
    let chunk_samples = (config.chunk_duration_secs * WHISPER_SAMPLE_RATE as f32) as usize;
    let overlap_samples = (config.overlap_secs * WHISPER_SAMPLE_RATE as f32) as usize;
    let min_samples = (config.min_audio_secs * WHISPER_SAMPLE_RATE as f32) as usize;

    // Create channel for audio data
    let (tx, rx): (Sender<RecordingMessage>, Receiver<RecordingMessage>) = mpsc::channel();

    // Audio buffer shared with recording callback
    let audio_buffer: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::new()));
    let audio_buffer_clone = Arc::clone(&audio_buffer);

    // Build input stream
    let stream = build_streaming_input::<f32>(
        &device,
        &supported_config.clone().into(),
        sample_format,
        audio_buffer_clone,
        tx.clone(),
        channels,
        Arc::clone(&stop_signal),
        device_sample_rate,
    )?;

    // Start recording
    stream
        .play()
        .map_err(|e| AudioError::StreamStart(e.to_string()))?;

    // Main processing loop
    let mut total_samples_processed: usize = 0;
    let mut accumulated_buffer: Vec<f32> = Vec::new();
    let mut time_offset_ms: u64 = 0;
    let mut last_text = String::new();

    loop {
        // Check for control messages from recording thread
        match rx.recv_timeout(std::time::Duration::from_millis(100)) {
            Ok(RecordingMessage::Stopped) => {
                break;
            }
            Ok(RecordingMessage::Error(e)) => {
                handler.on_error(&e);
                break;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // Check stop signal
                if stop_signal.load(Ordering::Relaxed) {
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                break;
            }
        }

        // Get accumulated audio from buffer
        {
            let mut buffer = audio_buffer.lock().unwrap();
            if !buffer.is_empty() {
                // Resample if needed
                if device_sample_rate != WHISPER_SAMPLE_RATE {
                    let resampled = simple_resample(&buffer, device_sample_rate, WHISPER_SAMPLE_RATE);
                    accumulated_buffer.extend(resampled);
                } else {
                    accumulated_buffer.extend(buffer.iter());
                }
                buffer.clear();
            }
        }

        // Process if we have enough audio
        if accumulated_buffer.len() >= chunk_samples ||
           (stop_signal.load(Ordering::Relaxed) && accumulated_buffer.len() >= min_samples) {
            // Get chunk to transcribe
            let chunk_end = accumulated_buffer.len().min(chunk_samples);
            let chunk: Vec<f32> = accumulated_buffer[..chunk_end].to_vec();

            // Transcribe the chunk
            match transcriber.transcribe(&chunk) {
                Ok(result) => {
                    for segment in &result.segments {
                        // Adjust timestamps relative to total audio
                        let adjusted_segment = Segment::new(
                            &segment.text,
                            time_offset_ms + segment.start_ms,
                            time_offset_ms + segment.end_ms,
                        );

                        // Deduplicate - skip if same as last text
                        let trimmed = segment.text.trim();
                        if !trimmed.is_empty() && trimmed != last_text {
                            handler.on_segment(&adjusted_segment, false);
                            last_text = trimmed.to_string();
                        }
                    }
                }
                Err(e) => {
                    handler.on_error(&format!("Transcription error: {}", e));
                }
            }

            // Update time offset
            let processed_samples = chunk_end.saturating_sub(overlap_samples);
            time_offset_ms += (processed_samples as f32 / WHISPER_SAMPLE_RATE as f32 * 1000.0) as u64;
            total_samples_processed += processed_samples;

            // Keep overlap for next chunk
            if accumulated_buffer.len() > overlap_samples {
                accumulated_buffer = accumulated_buffer[chunk_end.saturating_sub(overlap_samples)..].to_vec();
            } else {
                accumulated_buffer.clear();
            }
        }

        // Check stop signal
        if stop_signal.load(Ordering::Relaxed) && accumulated_buffer.len() < min_samples {
            // Process remaining audio if any
            if !accumulated_buffer.is_empty() && accumulated_buffer.len() >= min_samples / 2 {
                match transcriber.transcribe(&accumulated_buffer) {
                    Ok(result) => {
                        for segment in &result.segments {
                            let adjusted_segment = Segment::new(
                                &segment.text,
                                time_offset_ms + segment.start_ms,
                                time_offset_ms + segment.end_ms,
                            );
                            let trimmed = segment.text.trim();
                            if !trimmed.is_empty() && trimmed != last_text {
                                handler.on_segment(&adjusted_segment, false);
                            }
                        }
                    }
                    Err(e) => {
                        handler.on_error(&format!("Final transcription error: {}", e));
                    }
                }
                total_samples_processed += accumulated_buffer.len();
            }
            break;
        }
    }

    // Clean up
    drop(stream);
    handler.on_complete();

    let total_duration = total_samples_processed as f32 / WHISPER_SAMPLE_RATE as f32;
    Ok(total_duration)
}

/// Simple linear resampling (good enough for speech).
fn simple_resample(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if from_rate == to_rate {
        return samples.to_vec();
    }

    let ratio = to_rate as f64 / from_rate as f64;
    let output_len = (samples.len() as f64 * ratio) as usize;
    let mut output = Vec::with_capacity(output_len);

    for i in 0..output_len {
        let src_idx = i as f64 / ratio;
        let src_floor = src_idx.floor() as usize;
        let src_ceil = (src_floor + 1).min(samples.len() - 1);
        let frac = src_idx - src_floor as f64;

        let sample = if src_floor < samples.len() {
            samples[src_floor] * (1.0 - frac as f32) + samples[src_ceil] * frac as f32
        } else {
            0.0
        };
        output.push(sample);
    }

    output
}

/// Builds an input stream for streaming recording.
fn build_streaming_input<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    sample_format: SampleFormat,
    audio_buffer: Arc<Mutex<Vec<f32>>>,
    tx: Sender<RecordingMessage>,
    channels: usize,
    stop_signal: Arc<AtomicBool>,
    _device_sample_rate: u32,
) -> Result<cpal::Stream>
where
    T: Sample + cpal::SizedSample + 'static,
    f32: FromSample<T>,
{
    let err_tx = tx.clone();

    let stream = match sample_format {
        SampleFormat::F32 => device.build_input_stream(
            config,
            move |data: &[f32], _: &cpal::InputCallbackInfo| {
                if stop_signal.load(Ordering::Relaxed) {
                    let _ = tx.send(RecordingMessage::Stopped);
                    return;
                }

                let mut buffer = audio_buffer.lock().unwrap();

                // Convert to mono if needed
                if channels == 1 {
                    buffer.extend_from_slice(data);
                } else {
                    for chunk in data.chunks(channels) {
                        let sum: f32 = chunk.iter().sum();
                        buffer.push(sum / channels as f32);
                    }
                }
            },
            move |err| {
                let _ = err_tx.send(RecordingMessage::Error(err.to_string()));
            },
            None,
        ),
        SampleFormat::I16 => {
            let tx = tx.clone();
            device.build_input_stream(
                config,
                move |data: &[i16], _: &cpal::InputCallbackInfo| {
                    if stop_signal.load(Ordering::Relaxed) {
                        let _ = tx.send(RecordingMessage::Stopped);
                        return;
                    }

                    let mut buffer = audio_buffer.lock().unwrap();

                    if channels == 1 {
                        for &sample in data {
                            buffer.push(sample.to_float_sample().to_sample());
                        }
                    } else {
                        for chunk in data.chunks(channels) {
                            let sum: f32 = chunk
                                .iter()
                                .map(|&s| s.to_float_sample().to_sample::<f32>())
                                .sum();
                            buffer.push(sum / channels as f32);
                        }
                    }
                },
                move |err| {
                    let _ = err_tx.send(RecordingMessage::Error(err.to_string()));
                },
                None,
            )
        }
        SampleFormat::U16 => {
            let tx = tx.clone();
            device.build_input_stream(
                config,
                move |data: &[u16], _: &cpal::InputCallbackInfo| {
                    if stop_signal.load(Ordering::Relaxed) {
                        let _ = tx.send(RecordingMessage::Stopped);
                        return;
                    }

                    let mut buffer = audio_buffer.lock().unwrap();

                    if channels == 1 {
                        for &sample in data {
                            buffer.push(sample.to_float_sample().to_sample());
                        }
                    } else {
                        for chunk in data.chunks(channels) {
                            let sum: f32 = chunk
                                .iter()
                                .map(|&s| s.to_float_sample().to_sample::<f32>())
                                .sum();
                            buffer.push(sum / channels as f32);
                        }
                    }
                },
                move |err| {
                    let _ = err_tx.send(RecordingMessage::Error(err.to_string()));
                },
                None,
            )
        }
        _ => {
            return Err(AudioError::UnsupportedFormat(format!("Sample format {:?}", sample_format)).into());
        }
    };

    stream.map_err(|e| AudioError::StreamBuild(e.to_string()).into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_streaming_config_default() {
        let config = StreamingConfig::default();
        assert_eq!(config.chunk_duration_secs, 3.0);
        assert_eq!(config.overlap_secs, 0.2);
        assert_eq!(config.min_audio_secs, 1.0);
    }

    #[test]
    fn test_streaming_config_builder() {
        let config = StreamingConfig::new()
            .with_chunk_duration(5.0)
            .with_overlap(1.0)
            .with_min_audio(2.0);

        assert_eq!(config.chunk_duration_secs, 5.0);
        assert_eq!(config.overlap_secs, 1.0);
        assert_eq!(config.min_audio_secs, 2.0);
    }

    #[test]
    fn test_simple_resample_same_rate() {
        let samples = vec![1.0, 2.0, 3.0, 4.0];
        let result = simple_resample(&samples, 16000, 16000);
        assert_eq!(result.len(), samples.len());
    }

    #[test]
    fn test_simple_resample_downsample() {
        let samples: Vec<f32> = (0..1000).map(|i| i as f32 / 1000.0).collect();
        let result = simple_resample(&samples, 48000, 16000);
        // Should be roughly 1/3 the size
        assert!(result.len() < samples.len());
        assert!(result.len() > samples.len() / 4);
    }

    #[test]
    fn test_simple_resample_upsample() {
        let samples: Vec<f32> = (0..100).map(|i| i as f32 / 100.0).collect();
        let result = simple_resample(&samples, 8000, 16000);
        // Should be roughly 2x the size
        assert!(result.len() > samples.len());
        assert!(result.len() < samples.len() * 3);
    }
}
