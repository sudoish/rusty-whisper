# Rusty Whisper

A command-line tool for local speech-to-text transcription using [Whisper](https://github.com/openai/whisper), powered by [whisper.cpp](https://github.com/ggerganov/whisper.cpp) via Rust bindings.

## Features

- Local transcription (no API calls, fully offline)
- Multiple output formats: plain text, JSON, SRT, and WebVTT subtitles
- Support for various Whisper model sizes (tiny, base, small, medium, large)
- Multilingual support with automatic language detection
- Configurable CPU thread count for performance tuning

## Installation

### Prerequisites

- Rust 1.70 or later
- A Whisper GGML model file

### Build from source

```bash
cargo build --release
```

The binary will be available at `target/release/rusty-whisper`.

### Download a model

Download a Whisper model to the `models/` directory:

```bash
mkdir -p models
curl -L -o models/ggml-base.en.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin
```

Available models (English-only versions have `.en` suffix):

| Model | Size | English-only | Multilingual |
|-------|------|--------------|--------------|
| tiny | ~75 MB | `ggml-tiny.en.bin` | `ggml-tiny.bin` |
| base | ~142 MB | `ggml-base.en.bin` | `ggml-base.bin` |
| small | ~466 MB | `ggml-small.en.bin` | `ggml-small.bin` |
| medium | ~1.5 GB | `ggml-medium.en.bin` | `ggml-medium.bin` |
| large | ~3 GB | - | `ggml-large.bin` |

## Usage

```bash
# Basic transcription
rusty-whisper audio.wav

# Use a specific model
rusty-whisper audio.wav --model medium

# Output as JSON with timestamps
rusty-whisper audio.wav --format json > transcript.json

# Generate SRT subtitles
rusty-whisper video-audio.wav --format srt > subtitles.srt

# Use a specific language
rusty-whisper audio.wav --language es

# Verbose output with timing info
rusty-whisper audio.wav -v
```

### Options

| Flag | Description | Default |
|------|-------------|---------|
| `-m, --model <MODEL>` | Model name or path | `base.en` |
| `-l, --language <LANG>` | Language code (or `auto`) | `auto` |
| `-t, --threads <N>` | CPU threads for inference | `4` |
| `-f, --format <FMT>` | Output format: `text`, `json`, `srt`, `vtt` | `text` |
| `-v, --verbose` | Show processing details | off |

### Model path resolution

The tool searches for models in this order:
1. Direct path (if provided path exists)
2. `./models/ggml-{model}.bin`
3. `~/.cache/whisper/ggml-{model}.bin`

## Library Usage

Rusty Whisper can also be used as a library:

```rust
use rusty_whisper::stt::{WhisperTranscriber, Transcriber};
use rusty_whisper::audio::read_audio_file;

let audio = read_audio_file("audio.wav")?;
let transcriber = WhisperTranscriber::new("models/ggml-base.en.bin")?;
let result = transcriber.transcribe(&audio.samples)?;

println!("{}", result.text);
```

## Audio Format

Input audio must be a WAV file. The tool automatically resamples to 16kHz mono as required by Whisper.

## License

MIT
