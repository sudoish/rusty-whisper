//! Audio processing module.
//!
//! This module handles reading and processing audio for transcription.
//! Supports WAV files via the `hound` crate and microphone recording via `cpal`.

pub mod file;
pub mod mic;

pub use file::{read_audio_file, resample, AudioData, WHISPER_SAMPLE_RATE};
pub use mic::{get_input_device_info, record_from_mic, InputDeviceInfo, RecordingConfig};
