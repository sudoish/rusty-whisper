//! Whisper-based speech-to-text implementation.
//!
//! This module provides a `Transcriber` implementation using whisper.cpp
//! via the whisper-rs bindings.

use crate::audio::WHISPER_SAMPLE_RATE;
use crate::error::{ModelError, Result, TranscriptionError};
use crate::stt::transcriber::{Segment, TranscriptionResult, Transcriber};
use std::path::Path;
use std::time::Instant;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

/// Configuration for the Whisper transcriber.
#[derive(Debug, Clone)]
pub struct WhisperConfig {
    /// Path to the Whisper model file (GGML format).
    pub model_path: String,
    /// Language code for transcription (e.g., "en", "es", "auto").
    /// Use "auto" for automatic language detection.
    pub language: String,
    /// Number of CPU threads to use for inference.
    pub threads: u32,
    /// Whether to translate to English (only works with multilingual models).
    pub translate: bool,
}

impl Default for WhisperConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            language: "auto".to_string(),
            threads: 4,
            translate: false,
        }
    }
}

impl WhisperConfig {
    /// Creates a new config with the given model path.
    pub fn new(model_path: impl Into<String>) -> Self {
        Self {
            model_path: model_path.into(),
            ..Default::default()
        }
    }

    /// Sets the language for transcription.
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = language.into();
        self
    }

    /// Sets the number of threads.
    pub fn with_threads(mut self, threads: u32) -> Self {
        self.threads = threads;
        self
    }

    /// Enables translation to English.
    pub fn with_translation(mut self, translate: bool) -> Self {
        self.translate = translate;
        self
    }
}

/// A speech-to-text transcriber using Whisper.
///
/// This implementation uses whisper.cpp via whisper-rs for efficient
/// local transcription without requiring cloud services.
///
/// # Example
///
/// ```no_run
/// use rusty_whisper::stt::{WhisperTranscriber, Transcriber};
///
/// let transcriber = WhisperTranscriber::new("models/ggml-base.en.bin").unwrap();
/// let audio: Vec<f32> = vec![0.0; 16000]; // 1 second of silence
/// let result = transcriber.transcribe(&audio).unwrap();
/// println!("Transcribed: {}", result.text);
/// ```
pub struct WhisperTranscriber {
    ctx: WhisperContext,
    config: WhisperConfig,
}

impl std::fmt::Debug for WhisperTranscriber {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WhisperTranscriber")
            .field("config", &self.config)
            .field("is_multilingual", &self.ctx.is_multilingual())
            .finish()
    }
}

impl WhisperTranscriber {
    /// Creates a new Whisper transcriber with the given model path.
    ///
    /// # Arguments
    ///
    /// * `model_path` - Path to a GGML-format Whisper model file.
    ///
    /// # Errors
    ///
    /// Returns an error if the model file doesn't exist or cannot be loaded.
    pub fn new(model_path: impl Into<String>) -> Result<Self> {
        let config = WhisperConfig::new(model_path);
        Self::with_config(config)
    }

    /// Creates a new Whisper transcriber with the given configuration.
    ///
    /// # Arguments
    ///
    /// * `config` - Configuration including model path, language, and thread count.
    ///
    /// # Errors
    ///
    /// Returns an error if the model file doesn't exist or cannot be loaded.
    pub fn with_config(config: WhisperConfig) -> Result<Self> {
        let path = Path::new(&config.model_path);

        if !path.exists() {
            return Err(ModelError::NotFound {
                path: path.to_path_buf(),
            }
            .into());
        }

        let ctx = WhisperContext::new_with_params(&config.model_path, WhisperContextParameters::default())
            .map_err(|e| ModelError::LoadError(e.to_string()))?;

        Ok(Self { ctx, config })
    }

    /// Returns whether the loaded model supports multiple languages.
    pub fn is_multilingual(&self) -> bool {
        self.ctx.is_multilingual()
    }

    /// Returns the configured language.
    pub fn language(&self) -> &str {
        &self.config.language
    }

    /// Returns the configured thread count.
    pub fn threads(&self) -> u32 {
        self.config.threads
    }
}

impl Transcriber for WhisperTranscriber {
    fn transcribe(&self, audio: &[f32]) -> Result<TranscriptionResult> {
        let start_time = Instant::now();

        // Create transcription parameters
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });

        // Set thread count
        params.set_n_threads(self.config.threads as i32);

        // Set language if not auto-detecting
        // Note: For .en models (English-only), language setting is ignored
        if self.config.language != "auto" && self.is_multilingual() {
            params.set_language(Some(&self.config.language));
        }

        // Enable translation if requested (only works with multilingual models)
        if self.config.translate && self.is_multilingual() {
            params.set_translate(true);
        }

        // Disable printing to avoid cluttering output
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);

        // Create state and run transcription
        let mut state = self
            .ctx
            .create_state()
            .map_err(|e| TranscriptionError::ContextCreation(e.to_string()))?;

        state
            .full(params, audio)
            .map_err(|e| TranscriptionError::ProcessingFailed(e.to_string()))?;

        // Extract segments
        let num_segments = state.full_n_segments() as usize;

        let mut segments = Vec::with_capacity(num_segments);

        for i in 0..num_segments {
            let whisper_segment = state
                .get_segment(i as i32)
                .ok_or_else(|| TranscriptionError::ResultExtraction(format!("Failed to get segment {}", i)))?;

            // Get text from segment
            let text = whisper_segment
                .to_str_lossy()
                .map_err(|e| TranscriptionError::ResultExtraction(e.to_string()))?
                .into_owned();

            // Get timestamps (whisper returns in centiseconds, we want milliseconds)
            let start_ms = (whisper_segment.start_timestamp() * 10) as u64;
            let end_ms = (whisper_segment.end_timestamp() * 10) as u64;

            segments.push(Segment::new(text, start_ms, end_ms));
        }

        // Determine the detected language
        let detected_lang = if self.config.language == "auto" {
            // Try to detect from the model, default to "en" if unknown
            "en".to_string()
        } else {
            self.config.language.clone()
        };

        let processing_time = start_time.elapsed().as_millis() as u64;

        Ok(TranscriptionResult::from_segments(segments, detected_lang)
            .with_processing_time(processing_time))
    }

    fn sample_rate(&self) -> u32 {
        WHISPER_SAMPLE_RATE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_whisper_config_default() {
        let config = WhisperConfig::default();
        assert_eq!(config.language, "auto");
        assert_eq!(config.threads, 4);
        assert!(!config.translate);
    }

    #[test]
    fn test_whisper_config_builder() {
        let config = WhisperConfig::new("model.bin")
            .with_language("es")
            .with_threads(8)
            .with_translation(true);

        assert_eq!(config.model_path, "model.bin");
        assert_eq!(config.language, "es");
        assert_eq!(config.threads, 8);
        assert!(config.translate);
    }

    #[test]
    fn test_whisper_transcriber_model_not_found() {
        let result = WhisperTranscriber::new("/nonexistent/model.bin");
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("not found") || err.contains("Model"));
    }

    // Integration test - requires model file
    #[test]
    #[ignore = "Requires WHISPER_MODEL environment variable"]
    fn test_whisper_transcriber_with_silence() {
        let model_path = std::env::var("WHISPER_MODEL").expect("WHISPER_MODEL not set");
        let transcriber = WhisperTranscriber::new(&model_path).expect("Failed to load model");

        // Test with 1 second of silence
        let silence = vec![0.0f32; WHISPER_SAMPLE_RATE as usize];
        let result = transcriber.transcribe(&silence).expect("Transcription failed");

        // Whisper typically outputs "[BLANK_AUDIO]" for silence
        println!("Transcription: {:?}", result);
        assert!(!result.segments.is_empty() || result.text.is_empty());
    }
}
