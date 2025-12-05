//! Output handlers for streaming transcription.
//!
//! This module provides traits and implementations for handling transcription
//! output in real-time as segments are produced.

use crate::stt::Segment;
use std::io::{self, Write};

/// A handler for streaming transcription output.
///
/// Implementations of this trait receive transcription segments as they are
/// produced, allowing for real-time output display or processing.
pub trait OutputHandler: Send {
    /// Called when a new transcription segment is available.
    ///
    /// # Arguments
    ///
    /// * `segment` - The transcribed segment with text and timing information
    /// * `is_partial` - Whether this is a partial (incomplete) segment
    fn on_segment(&mut self, segment: &Segment, is_partial: bool);

    /// Called when transcription is complete.
    ///
    /// This is called after all segments have been processed, allowing
    /// handlers to perform cleanup or final output.
    fn on_complete(&mut self);

    /// Called when an error occurs during transcription.
    ///
    /// # Arguments
    ///
    /// * `error` - A description of the error that occurred
    fn on_error(&mut self, error: &str);
}

/// Terminal output handler that prints transcription in real-time.
///
/// This handler writes transcription segments to stdout as they are produced,
/// providing immediate feedback during streaming transcription.
///
/// # Example
///
/// ```
/// use rusty_whisper::output::handler::{OutputHandler, TerminalOutputHandler};
/// use rusty_whisper::stt::Segment;
///
/// let mut handler = TerminalOutputHandler::new();
/// let segment = Segment::new("Hello world", 0, 1000);
/// handler.on_segment(&segment, false);
/// handler.on_complete();
/// ```
pub struct TerminalOutputHandler {
    /// Whether to show timestamps with each segment.
    show_timestamps: bool,
    /// Whether to use inline mode (overwrite partial segments).
    inline_mode: bool,
    /// The last segment text (for deduplication).
    last_text: String,
    /// Whether we've printed anything yet.
    has_output: bool,
}

impl Default for TerminalOutputHandler {
    fn default() -> Self {
        Self::new()
    }
}

impl TerminalOutputHandler {
    /// Creates a new terminal output handler.
    pub fn new() -> Self {
        Self {
            show_timestamps: false,
            inline_mode: true,
            last_text: String::new(),
            has_output: false,
        }
    }

    /// Enables timestamp display for each segment.
    pub fn with_timestamps(mut self, show: bool) -> Self {
        self.show_timestamps = show;
        self
    }

    /// Enables inline mode (overwrite partial segments on same line).
    pub fn with_inline_mode(mut self, inline: bool) -> Self {
        self.inline_mode = inline;
        self
    }
}

impl OutputHandler for TerminalOutputHandler {
    fn on_segment(&mut self, segment: &Segment, is_partial: bool) {
        let text = segment.text.trim();

        // Skip empty segments
        if text.is_empty() {
            return;
        }

        // Skip if same as last (deduplication)
        if text == self.last_text {
            return;
        }
        self.last_text = text.to_string();

        if self.inline_mode && is_partial {
            // Overwrite current line for partial segments
            if self.show_timestamps {
                eprint!(
                    "\r[{} -> {}] {}",
                    format_time_short(segment.start_ms),
                    format_time_short(segment.end_ms),
                    text
                );
            } else {
                eprint!("\r{}", text);
            }
            // Clear rest of line in case new text is shorter
            eprint!("\x1b[K");
            let _ = io::stderr().flush();
        } else {
            // Print on new line for final segments
            if self.has_output && !is_partial {
                // Move to new line if we had partial output
                if self.inline_mode {
                    eprintln!();
                }
            }

            if self.show_timestamps {
                println!(
                    "[{} -> {}] {}",
                    format_time_short(segment.start_ms),
                    format_time_short(segment.end_ms),
                    text
                );
            } else {
                print!("{} ", text);
                let _ = io::stdout().flush();
            }
            self.has_output = true;
        }
    }

    fn on_complete(&mut self) {
        if self.has_output {
            // Ensure we end with a newline
            println!();
        }
    }

    fn on_error(&mut self, error: &str) {
        eprintln!("\nError: {}", error);
    }
}

/// Formats milliseconds as MM:SS.s for compact display.
fn format_time_short(ms: u64) -> String {
    let minutes = ms / 60_000;
    let seconds = (ms % 60_000) / 1_000;
    let tenths = (ms % 1_000) / 100;
    format!("{:02}:{:02}.{}", minutes, seconds, tenths)
}

/// A no-op output handler that discards all output.
///
/// Useful for testing or when output is not needed.
pub struct NullOutputHandler;

impl OutputHandler for NullOutputHandler {
    fn on_segment(&mut self, _segment: &Segment, _is_partial: bool) {}
    fn on_complete(&mut self) {}
    fn on_error(&mut self, _error: &str) {}
}

/// A collecting output handler that stores all segments.
///
/// Useful for testing or when you need to process all segments after completion.
pub struct CollectingOutputHandler {
    segments: Vec<Segment>,
    errors: Vec<String>,
}

impl Default for CollectingOutputHandler {
    fn default() -> Self {
        Self::new()
    }
}

impl CollectingOutputHandler {
    /// Creates a new collecting output handler.
    pub fn new() -> Self {
        Self {
            segments: Vec::new(),
            errors: Vec::new(),
        }
    }

    /// Returns the collected segments.
    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// Returns any errors that occurred.
    pub fn errors(&self) -> &[String] {
        &self.errors
    }

    /// Consumes the handler and returns the collected segments.
    pub fn into_segments(self) -> Vec<Segment> {
        self.segments
    }
}

impl OutputHandler for CollectingOutputHandler {
    fn on_segment(&mut self, segment: &Segment, _is_partial: bool) {
        self.segments.push(segment.clone());
    }

    fn on_complete(&mut self) {}

    fn on_error(&mut self, error: &str) {
        self.errors.push(error.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_time_short() {
        assert_eq!(format_time_short(0), "00:00.0");
        assert_eq!(format_time_short(1500), "00:01.5");
        assert_eq!(format_time_short(65000), "01:05.0");
        assert_eq!(format_time_short(125500), "02:05.5");
    }

    #[test]
    fn test_terminal_handler_default() {
        let handler = TerminalOutputHandler::new();
        assert!(!handler.show_timestamps);
        assert!(handler.inline_mode);
    }

    #[test]
    fn test_terminal_handler_builder() {
        let handler = TerminalOutputHandler::new()
            .with_timestamps(true)
            .with_inline_mode(false);
        assert!(handler.show_timestamps);
        assert!(!handler.inline_mode);
    }

    #[test]
    fn test_collecting_handler() {
        let mut handler = CollectingOutputHandler::new();

        handler.on_segment(&Segment::new("Hello", 0, 500), false);
        handler.on_segment(&Segment::new("World", 500, 1000), false);
        handler.on_error("test error");
        handler.on_complete();

        assert_eq!(handler.segments().len(), 2);
        assert_eq!(handler.segments()[0].text, "Hello");
        assert_eq!(handler.segments()[1].text, "World");
        assert_eq!(handler.errors().len(), 1);
        assert_eq!(handler.errors()[0], "test error");
    }

    #[test]
    fn test_null_handler() {
        let mut handler = NullOutputHandler;
        // Should not panic
        handler.on_segment(&Segment::new("test", 0, 100), false);
        handler.on_error("error");
        handler.on_complete();
    }
}
