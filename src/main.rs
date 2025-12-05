//! Rusty Whisper - Speech-to-text transcription CLI.
//!
//! A command-line tool for transcribing audio files or microphone input using Whisper.

use anyhow::{Context, Result};
use clap::Parser;
use rusty_whisper::audio::{
    get_input_device_info, read_audio_file, record_from_mic, AudioData, RecordingConfig,
};
use rusty_whisper::cli::Args;
use rusty_whisper::output::{format_output, TerminalOutputHandler};
use rusty_whisper::streaming::{stream_transcribe, StreamingConfig};
use rusty_whisper::stt::{Transcriber, WhisperConfig, WhisperTranscriber};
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
    // Handle streaming mode separately
    if args.stream {
        return run_streaming(args);
    }

    let start_time = Instant::now();

    // Resolve model path
    let model_path = args.resolve_model_path().map_err(|e| anyhow::anyhow!(e))?;

    if args.verbose {
        eprintln!("Model: {}", model_path.display());
        if args.record {
            eprintln!("Input: microphone");
        } else if let Some(ref input) = args.input {
            eprintln!("Input: {}", input.display());
        }
        eprintln!("Language: {}", args.language);
        eprintln!("Threads: {}", args.threads);
        eprintln!();
    }

    // Get audio from file or microphone
    let audio = if args.record {
        record_audio(args)?
    } else {
        load_audio_file(args)?
    };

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

/// Records audio from the microphone.
fn record_audio(args: &Args) -> Result<AudioData> {
    // Show device info in verbose mode
    if args.verbose {
        if let Ok(info) = get_input_device_info() {
            eprintln!("Recording device: {}", info.name);
            eprintln!(
                "Device config: {}Hz, {} channels, {}",
                info.sample_rate, info.channels, info.sample_format
            );
            eprintln!();
        }
    }

    // Build recording config
    let mut config = RecordingConfig::default();
    if let Some(duration) = args.duration {
        config = config.with_max_duration(duration);
    }

    // Create stop signal
    let stop_signal = Arc::new(AtomicBool::new(false));
    let stop_signal_clone = Arc::clone(&stop_signal);

    // Spawn thread to wait for Enter key
    let input_thread = std::thread::spawn(move || {
        let stdin = io::stdin();
        let mut stdin_lock = stdin.lock();
        let mut buf = String::new();
        let _ = stdin_lock.read_line(&mut buf);
        stop_signal_clone.store(true, Ordering::Relaxed);
    });

    // Print recording instructions
    if let Some(duration) = args.duration {
        eprintln!(
            "Recording... (press Enter to stop, max {:.0}s)",
            duration
        );
    } else {
        eprintln!("Recording... (press Enter to stop)");
    }

    let record_start = Instant::now();

    // Start recording
    let audio = record_from_mic(stop_signal, config).context("Failed to record audio")?;

    // Clean up input thread
    drop(input_thread);

    eprintln!(
        "Recorded {:.2}s of audio ({:.2}s elapsed)",
        audio.duration_secs,
        record_start.elapsed().as_secs_f32()
    );

    if args.verbose {
        eprintln!();
    }

    Ok(audio)
}

/// Loads audio from a file.
fn load_audio_file(args: &Args) -> Result<AudioData> {
    let input_path = args
        .input
        .as_ref()
        .expect("input path required when not recording");

    if args.verbose {
        eprint!("Loading audio... ");
        io::stderr().flush()?;
    }

    let audio_start = Instant::now();
    let audio = read_audio_file(input_path)
        .with_context(|| format!("Failed to read audio file: {}", input_path.display()))?;

    if args.verbose {
        eprintln!(
            "done ({:.2}s, {:.1}s audio)",
            audio_start.elapsed().as_secs_f32(),
            audio.duration_secs
        );
    }

    Ok(audio)
}

/// Runs streaming transcription from microphone.
fn run_streaming(args: &Args) -> Result<()> {
    let start_time = Instant::now();

    // Resolve model path
    let model_path = args.resolve_model_path().map_err(|e| anyhow::anyhow!(e))?;

    // Show device and model info
    if args.verbose {
        eprintln!("Model: {}", model_path.display());
        eprintln!("Mode: streaming");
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
    let total_duration = stream_transcribe(&transcriber, &mut handler, stop_signal, streaming_config)
        .context("Streaming transcription failed")?;

    // Print summary in verbose mode
    if args.verbose {
        eprintln!();
        eprintln!("--- Summary ---");
        eprintln!("Audio duration: {:.2}s", total_duration);
        eprintln!(
            "Total time: {:.2}s",
            start_time.elapsed().as_secs_f32()
        );
    }

    Ok(())
}
