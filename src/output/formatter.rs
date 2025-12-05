//! Output formatting for transcription results.
//!
//! Supports multiple output formats:
//! - Text: Plain text transcription
//! - JSON: Structured data with timestamps
//! - SRT: SubRip subtitle format
//! - VTT: WebVTT subtitle format

use crate::stt::TranscriptionResult;
use clap::ValueEnum;
use serde::Serialize;

/// Available output formats for transcription results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OutputFormat {
    /// Plain text output (just the transcription).
    Text,
    /// JSON output with segments and timestamps.
    Json,
    /// SRT subtitle format.
    Srt,
    /// WebVTT subtitle format.
    Vtt,
}

impl Default for OutputFormat {
    fn default() -> Self {
        Self::Text
    }
}

/// Formats a transcription result in the specified format.
///
/// # Arguments
///
/// * `result` - The transcription result to format
/// * `format` - The desired output format
///
/// # Returns
///
/// A string containing the formatted output.
///
/// # Example
///
/// ```
/// use rusty_whisper::stt::{Segment, TranscriptionResult};
/// use rusty_whisper::output::{format_output, OutputFormat};
///
/// let segments = vec![Segment::new("Hello world", 0, 1000)];
/// let result = TranscriptionResult::from_segments(segments, "en");
///
/// let text = format_output(&result, OutputFormat::Text);
/// assert_eq!(text, "Hello world");
/// ```
pub fn format_output(result: &TranscriptionResult, format: OutputFormat) -> String {
    match format {
        OutputFormat::Text => format_text(result),
        OutputFormat::Json => format_json(result),
        OutputFormat::Srt => format_srt(result),
        OutputFormat::Vtt => format_vtt(result),
    }
}

/// Formats the result as plain text.
fn format_text(result: &TranscriptionResult) -> String {
    result.text.clone()
}

/// JSON output structure for transcription results.
#[derive(Serialize)]
struct JsonOutput<'a> {
    text: &'a str,
    language: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    processing_time_ms: Option<u64>,
    segments: Vec<JsonSegment<'a>>,
}

#[derive(Serialize)]
struct JsonSegment<'a> {
    text: &'a str,
    start_ms: u64,
    end_ms: u64,
    start_time: String,
    end_time: String,
}

/// Formats the result as JSON.
fn format_json(result: &TranscriptionResult) -> String {
    let output = JsonOutput {
        text: &result.text,
        language: &result.language,
        processing_time_ms: result.processing_time_ms,
        segments: result
            .segments
            .iter()
            .map(|s| JsonSegment {
                text: &s.text,
                start_ms: s.start_ms,
                end_ms: s.end_ms,
                start_time: s.start_time_vtt(),
                end_time: s.end_time_vtt(),
            })
            .collect(),
    };

    serde_json::to_string_pretty(&output).unwrap_or_else(|_| "{}".to_string())
}

/// Formats the result as SRT subtitles.
///
/// SRT format:
/// ```text
/// 1
/// 00:00:00,000 --> 00:00:02,500
/// First subtitle text
///
/// 2
/// 00:00:02,500 --> 00:00:05,000
/// Second subtitle text
/// ```
fn format_srt(result: &TranscriptionResult) -> String {
    let mut output = String::new();

    for (i, segment) in result.segments.iter().enumerate() {
        // Segment number (1-indexed)
        output.push_str(&format!("{}\n", i + 1));

        // Timestamp line
        output.push_str(&format!(
            "{} --> {}\n",
            segment.start_time_srt(),
            segment.end_time_srt()
        ));

        // Text (trimmed)
        output.push_str(segment.text.trim());
        output.push_str("\n\n");
    }

    // Remove trailing newline
    output.trim_end().to_string()
}

/// Formats the result as WebVTT subtitles.
///
/// VTT format:
/// ```text
/// WEBVTT
///
/// 00:00:00.000 --> 00:00:02.500
/// First subtitle text
///
/// 00:00:02.500 --> 00:00:05.000
/// Second subtitle text
/// ```
fn format_vtt(result: &TranscriptionResult) -> String {
    let mut output = String::from("WEBVTT\n\n");

    for segment in &result.segments {
        // Timestamp line
        output.push_str(&format!(
            "{} --> {}\n",
            segment.start_time_vtt(),
            segment.end_time_vtt()
        ));

        // Text (trimmed)
        output.push_str(segment.text.trim());
        output.push_str("\n\n");
    }

    // Remove trailing newline
    output.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stt::Segment;

    fn sample_result() -> TranscriptionResult {
        let segments = vec![
            Segment::new("Hello world.", 0, 2500),
            Segment::new("How are you?", 2500, 5000),
        ];
        TranscriptionResult::from_segments(segments, "en").with_processing_time(150)
    }

    #[test]
    fn test_format_text() {
        let result = sample_result();
        let output = format_output(&result, OutputFormat::Text);
        assert_eq!(output, "Hello world. How are you?");
    }

    #[test]
    fn test_format_json() {
        let result = sample_result();
        let output = format_output(&result, OutputFormat::Json);

        // Parse to verify it's valid JSON
        let parsed: serde_json::Value = serde_json::from_str(&output).unwrap();

        assert_eq!(parsed["text"], "Hello world. How are you?");
        assert_eq!(parsed["language"], "en");
        assert_eq!(parsed["processing_time_ms"], 150);
        assert_eq!(parsed["segments"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn test_format_srt() {
        let result = sample_result();
        let output = format_output(&result, OutputFormat::Srt);

        assert!(output.starts_with("1\n"));
        assert!(output.contains("00:00:00,000 --> 00:00:02,500"));
        assert!(output.contains("Hello world."));
        assert!(output.contains("2\n"));
        assert!(output.contains("00:00:02,500 --> 00:00:05,000"));
        assert!(output.contains("How are you?"));
    }

    #[test]
    fn test_format_vtt() {
        let result = sample_result();
        let output = format_output(&result, OutputFormat::Vtt);

        assert!(output.starts_with("WEBVTT"));
        assert!(output.contains("00:00:00.000 --> 00:00:02.500"));
        assert!(output.contains("Hello world."));
        assert!(output.contains("00:00:02.500 --> 00:00:05.000"));
        assert!(output.contains("How are you?"));
    }

    #[test]
    fn test_output_format_default() {
        assert_eq!(OutputFormat::default(), OutputFormat::Text);
    }

    #[test]
    fn test_empty_segments() {
        let result = TranscriptionResult::from_segments(vec![], "en");

        assert_eq!(format_output(&result, OutputFormat::Text), "");
        assert!(format_output(&result, OutputFormat::Srt).is_empty());
        assert_eq!(format_output(&result, OutputFormat::Vtt), "WEBVTT");
    }
}
