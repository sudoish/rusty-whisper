//! Output formatting module.
//!
//! This module provides various output formats for transcription results,
//! including plain text, JSON, SRT subtitles, and VTT subtitles.
//!
//! It also provides streaming output handlers for real-time transcription.

mod formatter;
pub mod handler;

pub use formatter::{format_output, OutputFormat};
pub use handler::{
    CollectingOutputHandler, NullOutputHandler, OutputHandler, TerminalOutputHandler,
};
