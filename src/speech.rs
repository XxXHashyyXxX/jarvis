//! Text-to-speech with Piper (neural, local), played back through cpal.
//!
//! Piper runs as a CLI: each reply is synthesised to a temporary WAV file,
//! decoded with `hound`, resampled to the output device's rate and played
//! through cpal. Speech-dispatcher isn't involved.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock};
use std::thread::sleep;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample};
use regex::Regex;

use crate::audio::resample;
use crate::config::Cli;

pub struct Voice {
    piper: Option<Piper>,
}

struct Piper {
    bin: String,
    model: PathBuf,
    length_scale: f32,
    speaker: Option<u32>,
}

impl Voice {
    pub fn new(cli: &Cli) -> Result<Voice> {
        if cli.no_tts {
            return Ok(Voice { piper: None });
        }
        let model = cli.voice.clone();
        if !model.is_file() {
            bail!(
                "Piper voice not found at {m}\nDownload one (both the .onnx and .onnx.json), e.g.:\n  \
                 mkdir -p {dir}\n  \
                 curl -L -o {m} {base}.onnx\n  \
                 curl -L -o {m}.json {base}.onnx.json\n\
                 or pass --voice <path>. Run with --no-tts to skip speech.",
                m = model.display(),
                dir = model
                    .parent()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default(),
                base = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/en_GB-alan-medium",
            );
        }
        let json = PathBuf::from(format!("{}.json", model.display()));
        if !json.is_file() {
            bail!(
                "Piper voice config missing: {} must sit next to the .onnx",
                json.display()
            );
        }
        let bin = match &cli.piper_bin {
            Some(b) => b.clone(),
            None => find_piper()?,
        };
        Ok(Voice {
            piper: Some(Piper {
                bin,
                model,
                length_scale: cli.length_scale,
                speaker: cli.speaker,
            }),
        })
    }

    /// Speak and block until playback ends, so the mic doesn't hear Jarvis.
    pub fn say(&mut self, text: &str) {
        println!("JARVIS: {text}");
        let Some(piper) = &self.piper else { return };
        let spoken = for_speech(text);
        if spoken.is_empty() {
            return;
        }
        if let Err(e) = piper
            .synth(&spoken)
            .and_then(|(pcm, rate)| play(&pcm, rate))
        {
            eprintln!("tts error: {e:#}");
        }
    }
}

/// Arch packages name the binary `piper-tts` or `piper`, and `extra/piper` is
/// an unrelated mouse-configuration app. Pick the first one that looks like the
/// TTS engine.
fn find_piper() -> Result<String> {
    for cand in ["piper-tts", "piper"] {
        let out = Command::new(cand)
            .arg("--help")
            .stdin(Stdio::null())
            .output();
        if let Ok(o) = out {
            let help = format!(
                "{}{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
            if help.contains("--model") || help.contains("-m MODEL") {
                return Ok(cand.to_string());
            }
        }
    }
    Err(anyhow!(
        "couldn't find the Piper TTS binary (tried `piper-tts` and `piper`).\n\
         Install it with `yay -S piper-tts` (or `pipx install piper-tts`), or pass --piper-bin."
    ))
}

impl Piper {
    /// Synthesise to mono f32 samples plus their sample rate.
    fn synth(&self, text: &str) -> Result<(Vec<f32>, u32)> {
        let wav = std::env::temp_dir().join(format!("jarvis-tts-{}.wav", std::process::id()));
        let mut cmd = Command::new(&self.bin);
        cmd.arg("-m").arg(&self.model).arg("-f").arg(&wav);
        cmd.arg("--length_scale").arg(self.length_scale.to_string());
        if let Some(s) = self.speaker {
            cmd.arg("--speaker").arg(s.to_string());
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("running {}", self.bin))?;
        {
            use std::io::Write;
            let mut stdin = child.stdin.take().unwrap();
            // Piper treats each line as a separate utterance, so send one line.
            writeln!(stdin, "{}", text.replace('\n', " "))?;
        } // stdin closed here, so piper sees EOF
        let out = child.wait_with_output()?;
        if !out.status.success() {
            bail!(
                "piper failed ({}): {}",
                out.status,
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
        let pcm = read_wav(&wav);
        let _ = std::fs::remove_file(&wav);
        pcm
    }
}

fn read_wav(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut r = hound::WavReader::open(path).context("reading piper output")?;
    let spec = r.spec();
    let ch = spec.channels.max(1) as usize;
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<Result<_, _>>()?
        }
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
    };
    let mono = interleaved
        .chunks(ch)
        .map(|f| f.iter().sum::<f32>() / f.len() as f32)
        .collect();
    Ok((mono, spec.sample_rate))
}

/// Play mono samples on the default output device, blocking until finished.
fn play(pcm: &[f32], rate: u32) -> Result<()> {
    let device = cpal::default_host()
        .default_output_device()
        .context("no default output device")?;
    let config = device.default_output_config()?;
    let out_rate = config.sample_rate();
    let channels = config.channels() as usize;

    let samples = Arc::new(resample(pcm, rate, out_rate));
    let pos = Arc::new(AtomicUsize::new(0));

    macro_rules! build {
        ($t:ty) => {
            build_stream::<$t>(
                &device,
                &config.clone().into(),
                channels,
                samples.clone(),
                pos.clone(),
            )?
        };
    }
    let stream = match config.sample_format() {
        SampleFormat::F32 => build!(f32),
        SampleFormat::I16 => build!(i16),
        SampleFormat::I32 => build!(i32),
        SampleFormat::U16 => build!(u16),
        f => bail!("unsupported output sample format {f:?}"),
    };
    stream.play()?;
    while pos.load(Ordering::Relaxed) < samples.len() {
        sleep(Duration::from_millis(20));
    }
    // Let the device drain its buffer before the stream is dropped.
    sleep(Duration::from_millis(150));
    Ok(())
}

fn build_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    samples: Arc<Vec<f32>>,
    pos: Arc<AtomicUsize>,
) -> Result<cpal::Stream>
where
    T: SizedSample + FromSample<f32>,
{
    let stream = device.build_output_stream(
        *config,
        move |out: &mut [T], _: &_| {
            let mut i = pos.load(Ordering::Relaxed);
            for frame in out.chunks_mut(channels) {
                let s = samples.get(i).copied().unwrap_or(0.0);
                i += 1;
                for o in frame {
                    *o = T::from_sample(s);
                }
            }
            pos.store(i.min(samples.len()), Ordering::Relaxed);
        },
        |e| eprintln!("audio output error: {e}"),
        None,
    )?;
    Ok(stream)
}

/// Make model output fit to be read aloud: drop code blocks, markdown
/// symbols and URLs. The full text is still printed to the terminal.
pub fn for_speech(s: &str) -> String {
    static CODE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?s)```.*?```").unwrap());
    static LINK: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[([^\]]+)\]\([^)]+\)").unwrap());
    static URL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"https?://\S+").unwrap());
    static SYM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[*_`#>|]+").unwrap());
    static BULLET: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?m)^\s*(?:[-+]|\d+\.)\s+").unwrap());

    let s = CODE.replace_all(s, " (code shown in the terminal) ");
    let s = LINK.replace_all(&s, "$1");
    let s = URL.replace_all(&s, "a link");
    let s = BULLET.replace_all(&s, "");
    let s = SYM.replace_all(&s, "");
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    #[test]
    fn strips_markdown() {
        let s = super::for_speech(
            "**Done.** See [docs](https://x.y).\n```rs\nfn main(){}\n```\n- one\n- two",
        );
        assert_eq!(s, "Done. See docs. (code shown in the terminal) one two");
    }
}
