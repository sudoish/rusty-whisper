//! Rusty Whisper - Real-time speech-to-text transcription CLI.
//!
//! A command-line tool for streaming transcription from microphone using Whisper.

use anyhow::{Context, Result};
use clap::Parser;
use rusty_whisper::cli::Args;
use rusty_whisper::output::TerminalOutputHandler;
use rusty_whisper::streaming::{get_input_device_info, stream_transcribe, StreamingConfig};
use rusty_whisper::stt::{WhisperConfig, WhisperTranscriber};
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;
use whisper_rs::install_logging_hooks;

fn main() -> Result<()> {
    let args = Args::parse();

    // Suppress whisper.cpp logging output (unless we need verbose)
    if !args.verbose {
        install_logging_hooks();
    }

    // Run the streaming transcription
    if let Err(e) = run(&args) {
        // Print error to stderr
        eprintln!("Error: {}", e);

        // Print cause chain for debugging
        for cause in e.chain().skip(1) {
            eprintln!("Caused by: {}", cause);
        }

        std::process::exit(1);
    }

    Ok(())
}

fn run(args: &Args) -> Result<()> {
    let start_time = Instant::now();

    // Resolve model path
    let model_path = args.resolve_model_path().map_err(|e| anyhow::anyhow!(e))?;

    // Show device and model info
    if args.verbose {
        eprintln!("Model: {}", model_path.display());
        eprintln!("Language: {}", args.language);
        eprintln!("Threads: {}", args.threads);

        if let Ok(info) = get_input_device_info() {
            eprintln!("Recording device: {}", info.name);
            eprintln!(
                "Device config: {}Hz, {} channels, {}",
                info.sample_rate, info.channels, info.sample_format
            );
        }
        eprintln!();
    }

    // Initialize transcriber
    if args.verbose {
        eprint!("Loading model... ");
        io::stderr().flush()?;
    }

    let model_start = Instant::now();
    let config = WhisperConfig::new(model_path.to_string_lossy())
        .with_language(&args.language)
        .with_threads(args.threads);

    let transcriber = WhisperTranscriber::with_config(config)
        .with_context(|| format!("Failed to load model: {}", model_path.display()))?;

    if args.verbose {
        eprintln!("done ({:.2}s)", model_start.elapsed().as_secs_f32());
        if transcriber.is_multilingual() {
            eprintln!("Model type: multilingual");
        } else {
            eprintln!("Model type: English-only");
        }
        eprintln!();
    }

    // Create stop signal
    let stop_signal = Arc::new(AtomicBool::new(false));
    let stop_signal_clone = Arc::clone(&stop_signal);

    // Spawn thread to wait for Enter key
    std::thread::spawn(move || {
        let stdin = io::stdin();
        let mut stdin_lock = stdin.lock();
        let mut buf = String::new();
        let _ = stdin_lock.read_line(&mut buf);
        stop_signal_clone.store(true, Ordering::Relaxed);
    });

    // Print streaming instructions (minimal in non-verbose mode)
    if args.verbose {
        eprintln!("Streaming transcription... (press Enter to stop)");
        eprintln!();
    } else {
        eprintln!("Listening... (press Enter to stop)");
    }

    // Create output handler and streaming config
    let mut handler = TerminalOutputHandler::new().with_timestamps(args.verbose);

    let streaming_config = StreamingConfig::default();

    // Run streaming transcription
    let total_duration =
        stream_transcribe(&transcriber, &mut handler, stop_signal, streaming_config)
            .context("Streaming transcription failed")?;

    // Print summary in verbose mode
    if args.verbose {
        eprintln!();
        eprintln!("--- Summary ---");
        eprintln!("Audio duration: {:.2}s", total_duration);
        eprintln!("Total time: {:.2}s", start_time.elapsed().as_secs_f32());
    }

    Ok(())
}
