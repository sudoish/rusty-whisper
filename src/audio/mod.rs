//! Audio processing module.
//!
//! This module handles reading and processing audio for transcription.
//! Supports WAV files via the `hound` crate.

pub mod file;

pub use file::{read_audio_file, resample, AudioData, WHISPER_SAMPLE_RATE};
