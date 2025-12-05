# Rusty Whisper

A command-line tool for real-time speech-to-text streaming transcription using [Whisper](https://github.com/openai/whisper), powered by [whisper.cpp](https://github.com/ggerganov/whisper.cpp) via Rust bindings.

## Features

- Real-time streaming transcription from microphone
- Local transcription (no API calls, fully offline)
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

Simply run the command to start streaming transcription from your microphone:

```bash
# Start streaming transcription (press Enter to stop)
rusty-whisper

# Use a specific model
rusty-whisper --model medium

# Use a specific language
rusty-whisper --language es

# Verbose output with timing info
rusty-whisper -v
```

The tool will listen to your microphone and output transcribed text in real-time. Press Enter to stop.

### Options

| Flag | Description | Default |
|------|-------------|---------|
| `-m, --model <MODEL>` | Model name or path | `base.en` |
| `-l, --language <LANG>` | Language code (or `auto`) | `auto` |
| `-t, --threads <N>` | CPU threads for inference | `4` |
| `-v, --verbose` | Show processing details | off |

### Model path resolution

The tool searches for models in this order:
1. Direct path (if provided path exists)
2. `./models/ggml-{model}.bin`
3. `~/.cache/whisper/ggml-{model}.bin`

## Library Usage

Rusty Whisper can also be used as a library for streaming transcription:

```rust
use rusty_whisper::stt::WhisperTranscriber;
use rusty_whisper::streaming::{stream_transcribe, StreamingConfig};
use rusty_whisper::output::TerminalOutputHandler;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

let transcriber = WhisperTranscriber::new("models/ggml-base.en.bin")?;
let mut handler = TerminalOutputHandler::new();
let stop_signal = Arc::new(AtomicBool::new(false));
let config = StreamingConfig::default();

// Transcribes from microphone until stop_signal is set
let duration = stream_transcribe(&transcriber, &mut handler, stop_signal, config)?;
```

## License

MIT
