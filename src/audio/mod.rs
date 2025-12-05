//! Audio processing module.
//!
//! This module handles reading and processing audio files for transcription.
//! Currently supports WAV files via the `hound` crate.

mod file;

pub use file::{read_audio_file, AudioData, WHISPER_SAMPLE_RATE};
