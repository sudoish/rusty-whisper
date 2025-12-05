//! Transcriber trait and result types.
//!
//! This module defines the core interface for speech-to-text transcription.
//! The trait-based design allows for multiple implementations (Whisper, Vosk, etc.)
//! without changing application code.

use crate::error::Result;
use serde::{Deserialize, Serialize};

/// A single segment of transcribed speech.
///
/// Segments represent portions of audio that were transcribed together,
/// typically corresponding to sentences or phrases.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Segment {
    /// The transcribed text for this segment.
    pub text: String,
    /// Start time of the segment in milliseconds.
    pub start_ms: u64,
    /// End time of the segment in milliseconds.
    pub end_ms: u64,
}

impl Segment {
    /// Creates a new segment with the given text and timestamps.
    pub fn new(text: impl Into<String>, start_ms: u64, end_ms: u64) -> Self {
        Self {
            text: text.into(),
            start_ms,
            end_ms,
        }
    }

    /// Returns the duration of this segment in milliseconds.
    pub fn duration_ms(&self) -> u64 {
        self.end_ms.saturating_sub(self.start_ms)
    }

    /// Formats the start time as HH:MM:SS,mmm (SRT format).
    pub fn start_time_srt(&self) -> String {
        format_time_srt(self.start_ms)
    }

    /// Formats the end time as HH:MM:SS,mmm (SRT format).
    pub fn end_time_srt(&self) -> String {
        format_time_srt(self.end_ms)
    }

    /// Formats the start time as HH:MM:SS.mmm (VTT format).
    pub fn start_time_vtt(&self) -> String {
        format_time_vtt(self.start_ms)
    }

    /// Formats the end time as HH:MM:SS.mmm (VTT format).
    pub fn end_time_vtt(&self) -> String {
        format_time_vtt(self.end_ms)
    }
}

/// Formats milliseconds as HH:MM:SS,mmm (SRT format).
fn format_time_srt(ms: u64) -> String {
    let hours = ms / 3_600_000;
    let minutes = (ms % 3_600_000) / 60_000;
    let seconds = (ms % 60_000) / 1_000;
    let millis = ms % 1_000;
    format!("{:02}:{:02}:{:02},{:03}", hours, minutes, seconds, millis)
}

/// Formats milliseconds as HH:MM:SS.mmm (VTT format).
fn format_time_vtt(ms: u64) -> String {
    let hours = ms / 3_600_000;
    let minutes = (ms % 3_600_000) / 60_000;
    let seconds = (ms % 60_000) / 1_000;
    let millis = ms % 1_000;
    format!("{:02}:{:02}:{:02}.{:03}", hours, minutes, seconds, millis)
}

/// The result of a transcription operation.
///
/// Contains the full transcribed text along with individual segments
/// that include timing information.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptionResult {
    /// The complete transcribed text (all segments concatenated).
    pub text: String,
    /// Individual segments with timing information.
    pub segments: Vec<Segment>,
    /// The detected or specified language code.
    pub language: String,
    /// Processing time in milliseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub processing_time_ms: Option<u64>,
}

impl TranscriptionResult {
    /// Creates a new transcription result from segments.
    pub fn from_segments(segments: Vec<Segment>, language: impl Into<String>) -> Self {
        let text = segments
            .iter()
            .map(|s| s.text.trim())
            .collect::<Vec<_>>()
            .join(" ");

        Self {
            text,
            segments,
            language: language.into(),
            processing_time_ms: None,
        }
    }

    /// Sets the processing time.
    pub fn with_processing_time(mut self, ms: u64) -> Self {
        self.processing_time_ms = Some(ms);
        self
    }

    /// Returns the total duration of the audio in milliseconds.
    pub fn audio_duration_ms(&self) -> u64 {
        self.segments.last().map(|s| s.end_ms).unwrap_or(0)
    }
}

/// Trait for speech-to-text transcription providers.
///
/// This trait defines the interface that all STT implementations must follow.
/// It enables swapping between different backends (Whisper, Vosk, cloud APIs)
/// without changing application code.
///
/// # Example
///
/// ```no_run
/// use rusty_whisper::stt::{Transcriber, WhisperTranscriber};
///
/// fn transcribe_audio(transcriber: &impl Transcriber, audio: &[f32]) {
///     let result = transcriber.transcribe(audio).unwrap();
///     println!("Transcribed: {}", result.text);
/// }
/// ```
pub trait Transcriber {
    /// Transcribes audio samples to text.
    ///
    /// # Arguments
    ///
    /// * `audio` - Audio samples as f32 values in range [-1.0, 1.0]
    ///             at the sample rate returned by `sample_rate()`.
    ///
    /// # Returns
    ///
    /// Returns a `TranscriptionResult` containing the transcribed text
    /// and timing information, or an error if transcription fails.
    fn transcribe(&self, audio: &[f32]) -> Result<TranscriptionResult>;

    /// Returns the expected sample rate in Hz.
    ///
    /// Audio provided to `transcribe()` must be at this sample rate.
    /// For Whisper, this is always 16000 Hz.
    fn sample_rate(&self) -> u32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_segment_new() {
        let segment = Segment::new("Hello world", 0, 1000);
        assert_eq!(segment.text, "Hello world");
        assert_eq!(segment.start_ms, 0);
        assert_eq!(segment.end_ms, 1000);
    }

    #[test]
    fn test_segment_duration() {
        let segment = Segment::new("Test", 500, 1500);
        assert_eq!(segment.duration_ms(), 1000);
    }

    #[test]
    fn test_segment_time_formats() {
        // 1 hour, 23 minutes, 45 seconds, 678 milliseconds
        let ms = 3_600_000 + 23 * 60_000 + 45 * 1_000 + 678;
        let segment = Segment::new("Test", ms, ms + 1000);

        assert_eq!(segment.start_time_srt(), "01:23:45,678");
        assert_eq!(segment.start_time_vtt(), "01:23:45.678");
    }

    #[test]
    fn test_format_time_srt() {
        assert_eq!(format_time_srt(0), "00:00:00,000");
        assert_eq!(format_time_srt(1000), "00:00:01,000");
        assert_eq!(format_time_srt(61000), "00:01:01,000");
        assert_eq!(format_time_srt(3661500), "01:01:01,500");
    }

    #[test]
    fn test_transcription_result_from_segments() {
        let segments = vec![
            Segment::new("Hello", 0, 500),
            Segment::new("world", 500, 1000),
        ];

        let result = TranscriptionResult::from_segments(segments, "en");

        assert_eq!(result.text, "Hello world");
        assert_eq!(result.language, "en");
        assert_eq!(result.segments.len(), 2);
    }

    #[test]
    fn test_transcription_result_duration() {
        let segments = vec![
            Segment::new("First", 0, 1000),
            Segment::new("Last", 1000, 5000),
        ];

        let result = TranscriptionResult::from_segments(segments, "en");
        assert_eq!(result.audio_duration_ms(), 5000);
    }
}
