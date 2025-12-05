//! Command-line interface definitions.
//!
//! This module defines the CLI arguments using clap's derive macros,
//! providing a type-safe and self-documenting interface.

use crate::output::OutputFormat;
use clap::Parser;
use std::path::PathBuf;

/// Speech-to-text transcription using Whisper.
///
/// Transcribe audio files or record from microphone using the whisper.cpp engine.
/// Supports WAV files and microphone input, outputs in multiple formats.
#[derive(Parser, Debug)]
#[command(name = "rusty-whisper")]
#[command(author, version, about, long_about = None)]
#[command(after_help = "EXAMPLES:
    # Basic transcription from file
    rusty-whisper audio.wav

    # Record from microphone (press Enter to stop)
    rusty-whisper --record

    # Record with max duration of 30 seconds
    rusty-whisper --record --duration 30

    # Stream transcription in real-time as you speak
    rusty-whisper --stream

    # Use a specific model
    rusty-whisper audio.wav --model medium

    # Output as JSON with timestamps
    rusty-whisper audio.wav --format json > transcript.json

    # Generate SRT subtitles
    rusty-whisper video-audio.wav --format srt > subtitles.srt

    # Use a specific language
    rusty-whisper audio.wav --language es

    # Verbose output with timing info
    rusty-whisper audio.wav -v")]
pub struct Args {
    /// Path to the audio file to transcribe.
    ///
    /// Required unless --record or --stream is specified.
    #[arg(value_name = "FILE", required_unless_present_any = ["record", "stream"])]
    pub input: Option<PathBuf>,

    /// Record audio from microphone instead of reading from file.
    ///
    /// Press Enter to stop recording. Use with --duration to set a max length.
    #[arg(short, long)]
    pub record: bool,

    /// Stream transcription in real-time from microphone.
    ///
    /// Transcribes audio chunks as you speak, outputting text immediately.
    /// Press Enter to stop. Implicitly enables --record.
    #[arg(short, long)]
    pub stream: bool,

    /// Maximum recording duration in seconds (only with --record or --stream).
    ///
    /// If not specified, recording continues until Enter is pressed.
    #[arg(short = 'd', long, value_name = "SECONDS")]
    pub duration: Option<f32>,

    /// Whisper model to use.
    ///
    /// Can be a model name (tiny, base, small, medium, large) or a full path
    /// to a GGML model file. For English-only models, append ".en"
    /// (e.g., "base.en").
    #[arg(short, long, default_value = "base.en")]
    pub model: String,

    /// Language code for transcription.
    ///
    /// Use "auto" for automatic language detection (requires multilingual model).
    /// Common codes: en, es, fr, de, it, pt, ja, ko, zh.
    #[arg(short, long, default_value = "auto")]
    pub language: String,

    /// Number of CPU threads for inference.
    ///
    /// More threads can speed up transcription on multi-core systems.
    /// Default is 4, which works well for most systems.
    #[arg(short, long, default_value = "4")]
    pub threads: u32,

    /// Output format for the transcription.
    ///
    /// - text: Plain text (default)
    /// - json: JSON with segments and timestamps
    /// - srt: SubRip subtitle format
    /// - vtt: WebVTT subtitle format
    #[arg(short, long, value_enum, default_value = "text")]
    pub format: OutputFormat,

    /// Enable verbose output.
    ///
    /// Shows additional information like processing time and model details.
    #[arg(short, long)]
    pub verbose: bool,
}

impl Args {
    /// Resolves the model path from the model argument.
    ///
    /// Searches for the model in the following order:
    /// 1. Direct path (if the argument is a file path that exists)
    /// 2. ./models/ggml-{model}.bin
    /// 3. ~/.cache/whisper/ggml-{model}.bin
    ///
    /// Returns the resolved path or an error message with download instructions.
    pub fn resolve_model_path(&self) -> Result<PathBuf, String> {
        // Check if it's a direct path
        let direct_path = PathBuf::from(&self.model);
        if direct_path.exists() {
            return Ok(direct_path);
        }

        // Check local models directory
        let model_name = format!("ggml-{}.bin", self.model);
        let local_path = PathBuf::from("models").join(&model_name);
        if local_path.exists() {
            return Ok(local_path);
        }

        // Check user cache directory
        if let Some(home) = dirs_path() {
            let cache_path = home.join(".cache").join("whisper").join(&model_name);
            if cache_path.exists() {
                return Ok(cache_path);
            }
        }

        // Model not found - provide helpful error
        Err(format!(
            "Model '{}' not found.\n\n\
            Searched locations:\n\
            - {}\n\
            - ./models/{}\n\
            - ~/.cache/whisper/{}\n\n\
            To download a model, run:\n\
            curl -L -o models/{} \\\n  \
            https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{}",
            self.model,
            direct_path.display(),
            model_name,
            model_name,
            model_name,
            model_name
        ))
    }
}

/// Returns the user's home directory path.
fn dirs_path() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_args_parsing_basic() {
        let args = Args::parse_from(["rusty-whisper", "test.wav"]);
        assert_eq!(args.input, Some(PathBuf::from("test.wav")));
        assert_eq!(args.model, "base.en");
        assert_eq!(args.language, "auto");
        assert_eq!(args.threads, 4);
        assert_eq!(args.format, OutputFormat::Text);
        assert!(!args.verbose);
        assert!(!args.record);
        assert!(!args.stream);
    }

    #[test]
    fn test_args_parsing_record_mode() {
        let args = Args::parse_from(["rusty-whisper", "--record"]);
        assert!(args.record);
        assert!(!args.stream);
        assert!(args.input.is_none());
        assert!(args.duration.is_none());
    }

    #[test]
    fn test_args_parsing_stream_mode() {
        let args = Args::parse_from(["rusty-whisper", "--stream"]);
        assert!(args.stream);
        assert!(args.input.is_none());
        assert!(args.duration.is_none());
    }

    #[test]
    fn test_args_parsing_stream_short_flag() {
        let args = Args::parse_from(["rusty-whisper", "-s"]);
        assert!(args.stream);
    }

    #[test]
    fn test_args_parsing_record_with_duration() {
        let args = Args::parse_from(["rusty-whisper", "--record", "--duration", "30"]);
        assert!(args.record);
        assert!(args.input.is_none());
        assert_eq!(args.duration, Some(30.0));
    }

    #[test]
    fn test_args_parsing_record_short_flags() {
        let args = Args::parse_from(["rusty-whisper", "-r", "-d", "10"]);
        assert!(args.record);
        assert_eq!(args.duration, Some(10.0));
    }

    #[test]
    fn test_args_parsing_full() {
        let args = Args::parse_from([
            "rusty-whisper",
            "audio.wav",
            "--model",
            "medium",
            "--language",
            "es",
            "--threads",
            "8",
            "--format",
            "json",
            "-v",
        ]);

        assert_eq!(args.input, Some(PathBuf::from("audio.wav")));
        assert_eq!(args.model, "medium");
        assert_eq!(args.language, "es");
        assert_eq!(args.threads, 8);
        assert_eq!(args.format, OutputFormat::Json);
        assert!(args.verbose);
    }

    #[test]
    fn test_args_parsing_short_flags() {
        let args = Args::parse_from([
            "rusty-whisper",
            "audio.wav",
            "-m",
            "small",
            "-l",
            "fr",
            "-t",
            "2",
            "-f",
            "srt",
        ]);

        assert_eq!(args.model, "small");
        assert_eq!(args.language, "fr");
        assert_eq!(args.threads, 2);
        assert_eq!(args.format, OutputFormat::Srt);
    }

    #[test]
    fn test_model_path_resolution_not_found() {
        let args = Args::parse_from(["rusty-whisper", "test.wav", "-m", "nonexistent"]);
        let result = args.resolve_model_path();
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.contains("not found"));
        assert!(err.contains("curl"));
    }
}
