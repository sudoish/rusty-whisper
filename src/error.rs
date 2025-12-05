//! Error types for the rusty-whisper library.
//!
//! This module defines a unified error type using `thiserror` for ergonomic
//! error handling throughout the library.

use std::path::PathBuf;
use thiserror::Error;

/// The main error type for rusty-whisper operations.
///
/// This enum covers all possible errors that can occur during audio processing
/// and transcription. Each variant provides context about what went wrong.
#[derive(Error, Debug)]
pub enum Error {
    /// Error occurred while reading or processing an audio file.
    #[error("Audio error: {0}")]
    Audio(#[from] AudioError),

    /// Error occurred while loading or using the Whisper model.
    #[error("Model error: {0}")]
    Model(#[from] ModelError),

    /// Error occurred during the transcription process.
    #[error("Transcription error: {0}")]
    Transcription(#[from] TranscriptionError),

    /// Error occurred during output formatting.
    #[error("Output error: {0}")]
    Output(String),
}

/// Errors related to audio file operations.
#[derive(Error, Debug)]
pub enum AudioError {
    /// The audio file could not be found at the specified path.
    #[error("Audio file not found: {0}")]
    FileNotFound(PathBuf),

    /// The audio file format is not supported.
    #[error("Unsupported audio format: {0}")]
    UnsupportedFormat(String),

    /// The audio file could not be read.
    #[error("Failed to read audio file: {0}")]
    ReadError(String),

    /// The sample rate is not supported (must be 16kHz for Whisper).
    #[error("Unsupported sample rate: {rate}Hz (expected {expected}Hz)")]
    UnsupportedSampleRate { rate: u32, expected: u32 },

    /// Failed to resample audio to the target sample rate.
    #[error("Failed to resample audio: {0}")]
    ResampleError(String),

    /// Generic I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// No input device available.
    #[error("No audio input device found. Please check your microphone connection.")]
    NoInputDevice,

    /// Failed to get default input configuration.
    #[error("Failed to get input device configuration: {0}")]
    DeviceConfig(String),

    /// Failed to build input stream.
    #[error("Failed to build audio input stream: {0}")]
    StreamBuild(String),

    /// Failed to start recording stream.
    #[error("Failed to start recording: {0}")]
    StreamStart(String),

    /// Recording was interrupted.
    #[error("Recording interrupted: {0}")]
    RecordingInterrupted(String),
}

/// Errors related to model loading and configuration.
#[derive(Error, Debug)]
pub enum ModelError {
    /// The model file could not be found.
    #[error("Model not found: {path}\n\nTo download a model, run:\n  curl -L -o {path} https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin")]
    NotFound { path: PathBuf },

    /// The model file could not be loaded.
    #[error("Failed to load model: {0}")]
    LoadError(String),

    /// The model is invalid or corrupted.
    #[error("Invalid model file: {0}")]
    InvalidModel(String),
}

/// Errors that occur during transcription.
#[derive(Error, Debug)]
pub enum TranscriptionError {
    /// Failed to create a transcription context.
    #[error("Failed to create context: {0}")]
    ContextCreation(String),

    /// The transcription process failed.
    #[error("Transcription failed: {0}")]
    ProcessingFailed(String),

    /// Failed to extract results from the transcription.
    #[error("Failed to get transcription results: {0}")]
    ResultExtraction(String),
}

/// A convenient Result type alias for rusty-whisper operations.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_audio_error_display() {
        let err = AudioError::FileNotFound(PathBuf::from("/path/to/file.wav"));
        assert!(err.to_string().contains("/path/to/file.wav"));
    }

    #[test]
    fn test_model_error_includes_download_hint() {
        let err = ModelError::NotFound {
            path: PathBuf::from("models/ggml-base.en.bin"),
        };
        let msg = err.to_string();
        assert!(msg.contains("curl"));
        assert!(msg.contains("huggingface"));
    }

    #[test]
    fn test_error_conversion() {
        let audio_err = AudioError::ReadError("test".to_string());
        let err: Error = audio_err.into();
        assert!(matches!(err, Error::Audio(_)));
    }
}
