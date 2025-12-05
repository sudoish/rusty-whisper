//! # Rusty Whisper
//!
//! A Rust library for real-time speech-to-text streaming transcription using Whisper.
//!
//! This library provides streaming transcription from microphone input using the
//! whisper.cpp engine via whisper-rs bindings.
//!
//! ## Example - Streaming Transcription
//!
//! ```no_run
//! use rusty_whisper::stt::WhisperTranscriber;
//! use rusty_whisper::streaming::{stream_transcribe, StreamingConfig};
//! use rusty_whisper::output::TerminalOutputHandler;
//! use std::sync::atomic::AtomicBool;
//! use std::sync::Arc;
//!
//! let transcriber = WhisperTranscriber::new("models/ggml-base.en.bin").unwrap();
//! let mut handler = TerminalOutputHandler::new();
//! let stop_signal = Arc::new(AtomicBool::new(false));
//! let config = StreamingConfig::default();
//!
//! // Transcribes from microphone until stop_signal is set
//! let duration = stream_transcribe(&transcriber, &mut handler, stop_signal, config).unwrap();
//! ```

pub mod audio;
pub mod cli;
pub mod error;
pub mod output;
pub mod streaming;
pub mod stt;

pub use error::{Error, Result};
