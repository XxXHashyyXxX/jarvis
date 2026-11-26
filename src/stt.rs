//! Speech-to-text with whisper.cpp, plus wake-word extraction.

use std::path::Path;
use std::sync::LazyLock;

use anyhow::{Context, Result, bail};
use regex::Regex;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

pub struct Stt {
    ctx: WhisperContext,
    threads: i32,
}

impl Stt {
    pub fn load(model: &Path, threads: i32) -> Result<Stt> {
        if !model.is_file() {
            bail!(
                "whisper model not found at {}\n\
                 Download one, e.g.:\n  mkdir -p {} && curl -L -o {} \
                 https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin",
                model.display(),
                model
                    .parent()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default(),
                model.display()
            );
        }
        let path = model.to_str().context("model path is not valid UTF-8")?;
        let ctx = WhisperContext::new_with_params(path, WhisperContextParameters::default())
            .context("loading whisper model")?;
        Ok(Stt { ctx, threads })
    }

    /// Transcribe 16 kHz mono audio.
    pub fn transcribe(&self, audio: &[f32]) -> Result<String> {
        let mut state = self.ctx.create_state().context("creating whisper state")?;
        let mut p = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        p.set_n_threads(self.threads);
        p.set_language(Some("en"));
        p.set_translate(false);
        p.set_no_context(true);
        p.set_single_segment(false);
        p.set_suppress_blank(true);
        p.set_print_special(false);
        p.set_print_progress(false);
        p.set_print_realtime(false);
        p.set_print_timestamps(false);
        // Biases the decoder towards spelling the wake word correctly.
        p.set_initial_prompt("Jarvis.");

        // Whisper needs at least 1 s of input; pad short clips with silence.
        let mut buf = audio.to_vec();
        if buf.len() < 16_000 {
            buf.resize(16_000 + 1_600, 0.0);
        }
        state.full(p, &buf).context("running whisper")?;

        let mut text = String::new();
        for seg in state.as_iter() {
            // Skip segments whisper itself considers non-speech.
            if seg.no_speech_probability() > 0.8 {
                continue;
            }
            if let Ok(s) = seg.to_str_lossy() {
                text.push_str(&s);
            }
        }
        Ok(clean(&text))
    }
}

/// Remove whisper's non-speech annotations like "[BLANK_AUDIO]" or "(music)".
fn clean(s: &str) -> String {
    static NOISE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*").unwrap());
    NOISE
        .replace_all(s, " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub enum Wake {
    /// No wake word in this utterance.
    None,
    /// "Jarvis" was said with nothing after it, so wait for the command.
    Alone,
    /// "Jarvis, <command>".
    Command(String),
}

/// Find the wake word and return what follows it. Also accepts common
/// mis-hearings ("Jervis", "Jarvez").
pub fn wake(text: &str) -> Wake {
    static RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)\b(?:j[ae]rv[iue][sz]|jarvice)\b").unwrap());
    let Some(m) = RE.find(text) else {
        return Wake::None;
    };
    let rest = text[m.end()..]
        .trim_start_matches(|c: char| c.is_ascii_punctuation() || c.is_whitespace())
        .trim();
    if rest.chars().filter(|c| c.is_alphanumeric()).count() < 2 {
        Wake::Alone
    } else {
        Wake::Command(rest.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wake_word() {
        assert!(matches!(wake("hello there"), Wake::None));
        assert!(matches!(wake("Jarvis."), Wake::Alone));
        assert!(matches!(wake(" Hey, Jarvis?"), Wake::Alone));
        match wake("Okay Jarvis, what's the weather like?") {
            Wake::Command(c) => assert_eq!(c, "what's the weather like?"),
            _ => panic!(),
        }
        assert!(matches!(wake("jervis open my notes"), Wake::Command(_)));
    }

    #[test]
    fn cleans_annotations() {
        assert_eq!(clean(" [BLANK_AUDIO] Jarvis (music) hi"), "Jarvis hi");
    }
}
