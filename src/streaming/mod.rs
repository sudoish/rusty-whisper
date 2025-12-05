//! Streaming transcription module.
//!
//! This module provides real-time streaming transcription by recording audio
//! in chunks and transcribing them as they become available.

mod transcriber;

pub use transcriber::{stream_transcribe, StreamingConfig};
