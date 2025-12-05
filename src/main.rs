//! Rusty Whisper - Speech-to-text transcription CLI.
//!
//! A command-line tool for transcribing audio files using Whisper.

use anyhow::{Context, Result};
use clap::Parser;
use rusty_whisper::audio::read_audio_file;
use rusty_whisper::cli::Args;
use rusty_whisper::output::format_output;
use rusty_whisper::stt::{Transcriber, WhisperConfig, WhisperTranscriber};
use std::io::{self, Write};
use std::time::Instant;

fn main() -> Result<()> {
    let args = Args::parse();

    // Run the transcription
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

    if args.verbose {
        eprintln!("Model: {}", model_path.display());
        eprintln!("Input: {}", args.input.display());
        eprintln!("Language: {}", args.language);
        eprintln!("Threads: {}", args.threads);
        eprintln!();
    }

    // Load audio file
    if args.verbose {
        eprint!("Loading audio... ");
        io::stderr().flush()?;
    }

    let audio_start = Instant::now();
    let audio = read_audio_file(&args.input)
        .with_context(|| format!("Failed to read audio file: {}", args.input.display()))?;

    if args.verbose {
        eprintln!(
            "done ({:.2}s, {:.1}s audio)",
            audio_start.elapsed().as_secs_f32(),
            audio.duration_secs
        );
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
    }

    // Run transcription
    if args.verbose {
        eprint!("Transcribing... ");
        io::stderr().flush()?;
    }

    let transcribe_start = Instant::now();
    let result = transcriber
        .transcribe(&audio.samples)
        .context("Transcription failed")?;

    if args.verbose {
        eprintln!("done ({:.2}s)", transcribe_start.elapsed().as_secs_f32());
        eprintln!();
    }

    // Format and output results
    let output = format_output(&result, args.format);
    println!("{}", output);

    // Print summary in verbose mode
    if args.verbose {
        eprintln!();
        eprintln!("--- Summary ---");
        eprintln!("Audio duration: {:.2}s", audio.duration_secs);
        eprintln!(
            "Processing time: {:.2}s",
            start_time.elapsed().as_secs_f32()
        );
        eprintln!("Segments: {}", result.segments.len());

        if let Some(proc_time) = result.processing_time_ms {
            let speed = audio.duration_secs / (proc_time as f32 / 1000.0);
            eprintln!("Speed: {:.1}x realtime", speed);
        }
    }

    Ok(())
}
