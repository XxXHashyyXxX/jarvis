use std::path::PathBuf;
use std::time::Duration;

use clap::Parser;

/// JARVIS: always-listening voice assistant backed by Claude Code, with an
/// Ollama fallback for when Claude can't be reached.
#[derive(Parser, Debug, Clone)]
#[command(version, about)]
pub struct Cli {
    /// Path to a whisper.cpp GGML model (e.g. ggml-base.en.bin).
    #[arg(long, default_value_os_t = default_model_path())]
    pub whisper_model: PathBuf,

    /// Threads for whisper inference.
    #[arg(long, default_value_t = 4)]
    pub whisper_threads: i32,

    /// Input device: substring of its id or description (see --list-devices).
    #[arg(long)]
    pub input_device: Option<String>,

    /// Record your voice and save a voiceprint, then exit.
    #[arg(long)]
    pub enroll: bool,

    /// Speaker-embedding model (sherpa-onnx .onnx) for voice ID.
    #[arg(long, default_value_os_t = crate::voice_id::default_model())]
    pub speaker_model: PathBuf,

    /// Where the voiceprint made by --enroll is stored.
    #[arg(long, default_value_os_t = data_dir().join("voiceprint.json"))]
    pub voiceprint: PathBuf,

    /// Similarity (0-1) needed to count as you. Default: calibrated by --enroll.
    #[arg(long)]
    pub speaker_threshold: Option<f32>,

    /// Text mode only: who is typing (`me`, `guest`, `guest-male`, `guest-female`).
    #[arg(long = "as", default_value = "me",
          value_parser = ["me", "guest", "guest-male", "guest-female"])]
    pub as_speaker: String,

    /// List audio input devices and exit.
    #[arg(long)]
    pub list_devices: bool,

    /// Minimum RMS level counted as speech (0.0-1.0). The effective threshold
    /// adapts upwards to background noise.
    #[arg(long, default_value_t = 0.012)]
    pub vad_threshold: f32,

    /// Seconds to keep listening without the wake word after "Jarvis" alone
    /// or after a reply. 0 disables follow-ups.
    #[arg(long, default_value_t = 8.0)]
    pub follow_up_secs: f32,

    /// Ollama model to use as the fallback. It must support tool calling.
    #[arg(long, default_value = "llama3.1:8b")]
    pub ollama_model: String,

    /// Base URL of the Ollama server.
    #[arg(long, default_value = "http://127.0.0.1:11434")]
    pub ollama_url: String,

    /// Path to the `claude` binary.
    #[arg(long, default_value = "claude")]
    pub claude_bin: String,

    /// Kill `claude -p` if it runs longer than this many seconds.
    #[arg(long, default_value_t = 600)]
    pub claude_timeout: u64,

    /// Directory holding claude.md (Claude's memory) and ollama.jsonl.
    #[arg(long, default_value_os_t = default_history_dir())]
    pub history_dir: PathBuf,

    /// Size budget for Claude's memory file (claude.md), in KB. It's sent
    /// with every request, so bigger means slower and pricier requests.
    #[arg(long, default_value_t = 12)]
    pub memory_kb: usize,

    /// Type commands on stdin instead of speaking (skips the mic, wake word and whisper).
    #[arg(long)]
    pub text: bool,

    /// Print replies instead of speaking them.
    #[arg(long)]
    pub no_tts: bool,

    /// Skip the connectivity check and force a backend, for testing:
    /// `claude`, `network` (Ollama network repair) or `claude-down` (Ollama read-only).
    #[arg(long, value_parser = ["claude", "network", "claude-down"])]
    pub force_route: Option<String>,

    /// Piper voice model (.onnx; its .onnx.json must sit next to it).
    #[arg(long, default_value_os_t = default_voice_path())]
    pub voice: PathBuf,

    /// Piper binary. Auto-detected (`piper-tts`, then `piper`) if omitted.
    #[arg(long)]
    pub piper_bin: Option<String>,

    /// Piper speaking pace: 1.0 is the voice's natural speed, lower is faster.
    #[arg(long, default_value_t = 0.85)]
    pub length_scale: f32,

    /// Speaker id, for multi-speaker voices.
    #[arg(long)]
    pub speaker: Option<u32>,
}

impl Cli {
    /// The list of paths Claude created (and so may delete).
    pub fn ledger(&self) -> PathBuf {
        self.history_dir
            .parent()
            .map(|p| p.join("created_files.txt"))
            .unwrap_or_else(|| self.history_dir.join("created_files.txt"))
    }
    pub fn claude_timeout(&self) -> Duration {
        Duration::from_secs(self.claude_timeout)
    }
}

pub fn home() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/home/hashyy"))
}

fn default_history_dir() -> PathBuf {
    let state = std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".local/state"));
    state.join("jarvis/history")
}

pub fn data_dir() -> PathBuf {
    std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".local/share"))
        .join("jarvis")
}

fn default_voice_path() -> PathBuf {
    data_dir().join("voices/en_GB-alan-medium.onnx")
}

fn default_model_path() -> PathBuf {
    data_dir().join("models/ggml-base.en.bin")
}
