//! # Rusty Whisper
//!
//! A Rust library for speech-to-text transcription using Whisper.
//!
//! This library provides a clean, trait-based interface for transcribing audio
//! files using the whisper.cpp engine via whisper-rs bindings.
//!
//! ## Example
//!
//! ```no_run
//! use rusty_whisper::stt::{WhisperTranscriber, Transcriber};
//! use rusty_whisper::audio::read_audio_file;
//!
//! let audio = read_audio_file("audio.wav").unwrap();
//! let transcriber = WhisperTranscriber::new("models/ggml-base.en.bin").unwrap();
//! let result = transcriber.transcribe(&audio.samples).unwrap();
//! println!("{}", result.text);
//! ```

pub mod audio;
pub mod cli;
pub mod error;
pub mod output;
pub mod streaming;
pub mod stt;

pub use error::{Error, Result};
