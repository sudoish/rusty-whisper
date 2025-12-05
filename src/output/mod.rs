//! Output formatting module.
//!
//! This module provides various output formats for transcription results,
//! including plain text, JSON, SRT subtitles, and VTT subtitles.

mod formatter;

pub use formatter::{format_output, OutputFormat};
