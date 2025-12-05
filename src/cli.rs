//! Command-line interface definitions.
//!
//! This module defines the CLI arguments using clap's derive macros,
//! providing a type-safe and self-documenting interface.

use clap::Parser;
use std::path::PathBuf;

/// Real-time speech-to-text transcription using Whisper.
///
/// Stream transcription from microphone in real-time using the whisper.cpp engine.
/// Press Enter to stop. Outputs transcribed text as you speak.
#[derive(Parser, Debug)]
#[command(name = "rusty-whisper")]
#[command(author, version, about, long_about = None)]
#[command(after_help = "EXAMPLES:
    # Start streaming transcription (press Enter to stop)
    rusty-whisper

    # Use a specific model
    rusty-whisper --model medium

    # Use a specific language
    rusty-whisper --language es

    # Verbose output with timing info
    rusty-whisper -v")]
pub struct Args {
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
    fn test_args_parsing_defaults() {
        let args = Args::parse_from(["rusty-whisper"]);
        assert_eq!(args.model, "base.en");
        assert_eq!(args.language, "auto");
        assert_eq!(args.threads, 4);
        assert!(!args.verbose);
    }

    #[test]
    fn test_args_parsing_with_options() {
        let args = Args::parse_from([
            "rusty-whisper",
            "--model",
            "medium",
            "--language",
            "es",
            "--threads",
            "8",
            "-v",
        ]);

        assert_eq!(args.model, "medium");
        assert_eq!(args.language, "es");
        assert_eq!(args.threads, 8);
        assert!(args.verbose);
    }

    #[test]
    fn test_args_parsing_short_flags() {
        let args = Args::parse_from([
            "rusty-whisper",
            "-m",
            "small",
            "-l",
            "fr",
            "-t",
            "2",
        ]);

        assert_eq!(args.model, "small");
        assert_eq!(args.language, "fr");
        assert_eq!(args.threads, 2);
    }

    #[test]
    fn test_model_path_resolution_not_found() {
        let args = Args::parse_from(["rusty-whisper", "-m", "nonexistent"]);
        let result = args.resolve_model_path();
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.contains("not found"));
        assert!(err.contains("curl"));
    }
}
