//! Speech-to-text module.
//!
//! This module provides the core transcription functionality through a
//! trait-based interface, allowing for different STT backends.

mod transcriber;
mod whisper;

pub use transcriber::{Segment, TranscriptionResult, Transcriber};
pub use whisper::{WhisperConfig, WhisperTranscriber};
