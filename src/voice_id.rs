//! Who is speaking: Hashyy or a guest, and (for guests) a pitch-based guess at
//! male/female, used to pick "sir" / "ma'am".
//!
//! Speaker verification uses a sherpa-onnx speaker-embedding model (CAM++ by
//! default). Each utterance becomes a vector; its cosine similarity to the
//! enrolled voiceprints decides "me" vs "guest". There are two voiceprints:
//! one from sentences, and one from the word "Jarvis" alone. A bare "Jarvis"
//! is too short to compare against sentences reliably, but compares well
//! against other recordings of the same word.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use sherpa_onnx::{SpeakerEmbeddingExtractor, SpeakerEmbeddingExtractorConfig};

use crate::audio::{Mic, Segmenter, WHISPER_RATE};
use crate::config::Cli;

const VOICEPRINT_VERSION: u32 = 2;

/// Below this much actual speech, the sentence voiceprint isn't used.
const MIN_SENTENCE_SECONDS: f32 = 0.9;

/// Pitch boundaries (median F0) for the gender guess. Between them: unsure.
const MALE_BELOW_HZ: f32 = 150.0;
const FEMALE_ABOVE_HZ: f32 = 175.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gender {
    Male,
    Female,
    Unknown,
}

impl Gender {
    pub fn name(self) -> &'static str {
        match self {
            Gender::Male => "male",
            Gender::Female => "female",
            Gender::Unknown => "unknown",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Speaker {
    Me,
    Guest(Gender),
}

impl Speaker {
    pub fn is_me(&self) -> bool {
        matches!(self, Speaker::Me)
    }

    /// How Jarvis addresses this person; `None` means no honorific.
    pub fn title(&self) -> Option<&'static str> {
        match self {
            Speaker::Me | Speaker::Guest(Gender::Male) => Some("sir"),
            Speaker::Guest(Gender::Female) => Some("ma'am"),
            Speaker::Guest(Gender::Unknown) => None,
        }
    }

    /// "hashyy" or "guest", as stored in the history.
    pub fn tag(&self) -> &'static str {
        if self.is_me() { "hashyy" } else { "guest" }
    }

    /// One line for model prompts.
    pub fn describe(&self) -> String {
        match self {
            Speaker::Me => "Hashyy (the owner). Address him as \"sir\".".into(),
            Speaker::Guest(Gender::Unknown) => {
                "a GUEST, not Hashyy. Their gender is unclear: don't use \"sir\" or \"ma'am\"."
                    .into()
            }
            Speaker::Guest(_) => format!(
                "a GUEST, not Hashyy. Address them as \"{}\".",
                self.title().unwrap_or_default()
            ),
        }
    }
}

/// Fill a phrase template: `{sir}` becomes the speaker's title. With no
/// title, ", {sir}" disappears entirely ("Yes, {sir}?" becomes "Yes?").
pub fn address(template: &str, title: Option<&str>) -> String {
    match title {
        Some(t) => template.replace("{sir}", t),
        None => template
            .replace(", {sir}", "")
            .replace(" {sir}", "")
            .replace("{sir}", ""),
    }
}

#[derive(Serialize, Deserialize, Clone)]
struct Print {
    embedding: Vec<f32>,
    threshold: f32,
    samples: usize,
    /// Leave-one-out similarities from enrollment: each sample against the
    /// average of the others, which is how real utterances get scored.
    loo_min: f32,
    loo_avg: f32,
}

#[derive(Serialize, Deserialize)]
struct Voiceprint {
    version: u32,
    model: String,
    sentence: Print,
    wake: Print,
}

pub struct VoiceId {
    extractor: SpeakerEmbeddingExtractor,
    print: Voiceprint,
}

impl VoiceId {
    /// Load the model and voiceprint. Returns `None` (with a warning) if
    /// either is missing; Jarvis then treats every speaker as Hashyy.
    pub fn load(cli: &Cli) -> Option<VoiceId> {
        let extractor = match extractor(&cli.speaker_model) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("voice ID disabled: {e:#}");
                return None;
            }
        };
        let text = std::fs::read_to_string(&cli.voiceprint).ok();
        let print: Option<Voiceprint> = text.as_deref().and_then(|s| serde_json::from_str(s).ok());
        let Some(mut print) = print.filter(|p| p.version == VOICEPRINT_VERSION) else {
            eprintln!(
                "voice ID disabled: {} {} (run `jarvis --enroll`)",
                cli.voiceprint.display(),
                if text.is_some() {
                    "is from an older version"
                } else {
                    "doesn't exist"
                },
            );
            return None;
        };
        if print.sentence.embedding.len() != extractor.dim() as usize {
            eprintln!(
                "voice ID disabled: voiceprint was made with a different model; re-run `jarvis --enroll`"
            );
            return None;
        }
        if let Some(t) = cli.speaker_threshold {
            print.sentence.threshold = t;
            print.wake.threshold = t;
        }
        eprintln!(
            "voice ID on (thresholds: sentence {:.2}, wake word {:.2})",
            print.sentence.threshold, print.wake.threshold
        );
        Some(VoiceId { extractor, print })
    }

    /// Classify an utterance (16 kHz mono) that contains the wake word.
    /// It counts as Hashyy if either voiceprint accepts it.
    pub fn identify(&self, audio: &[f32]) -> Speaker {
        let speech = trim_silence(audio);
        let secs = speech.len() as f32 / WHISPER_RATE as f32;
        let Some(emb) = embed(&self.extractor, speech) else {
            eprintln!("speaker: couldn't analyse {secs:.1}s of speech; assuming Hashyy");
            return Speaker::Me;
        };
        let f0 = median_f0(speech);
        let wake = cosine(&emb, &self.print.wake.embedding);
        let sentence =
            (secs >= MIN_SENTENCE_SECONDS).then(|| cosine(&emb, &self.print.sentence.embedding));
        let me = wake >= self.print.wake.threshold
            || sentence.is_some_and(|s| s >= self.print.sentence.threshold);

        let detail = format!(
            "wake {wake:.2}/{:.2}, sentence {}/{:.2}, {secs:.1}s speech, pitch {}",
            self.print.wake.threshold,
            sentence
                .map(|s| format!("{s:.2}"))
                .unwrap_or_else(|| "-".into()),
            self.print.sentence.threshold,
            f0.map(|f| format!("{f:.0} Hz"))
                .unwrap_or_else(|| "?".into()),
        );
        if me {
            eprintln!("speaker: Hashyy ({detail})");
            Speaker::Me
        } else {
            let g = gender_from_f0(f0);
            eprintln!("speaker: guest, {} ({detail})", g.name());
            Speaker::Guest(g)
        }
    }
}

fn extractor(model: &Path) -> Result<SpeakerEmbeddingExtractor> {
    if !model.is_file() {
        bail!(
            "speaker model not found at {m}. Download it with:\n  curl -L -o {m} \
             https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/{f}",
            m = model.display(),
            f = model
                .file_name()
                .map(|f| f.to_string_lossy())
                .unwrap_or_default(),
        );
    }
    let cfg = SpeakerEmbeddingExtractorConfig {
        model: Some(model.to_string_lossy().into_owned()),
        num_threads: 2,
        ..Default::default()
    };
    SpeakerEmbeddingExtractor::create(&cfg)
        .ok_or_else(|| anyhow!("failed to load speaker model {}", model.display()))
}

fn embed(ex: &SpeakerEmbeddingExtractor, audio: &[f32]) -> Option<Vec<f32>> {
    let stream = ex.create_stream()?;
    stream.accept_waveform(WHISPER_RATE as i32, audio);
    stream.input_finished();
    if !ex.is_ready(&stream) {
        return None;
    }
    let mut v = ex.compute(&stream)?;
    normalize(&mut v);
    Some(v)
}

fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

/// Cut the silence the segmenter keeps around each utterance, leaving
/// ~100 ms of margin. Silence dilutes the voice in an embedding.
pub fn trim_silence(x: &[f32]) -> &[f32] {
    let frame = WHISPER_RATE as usize * 30 / 1000;
    let rms: Vec<f32> = x
        .chunks(frame)
        .map(|f| (f.iter().map(|s| s * s).sum::<f32>() / f.len() as f32).sqrt())
        .collect();
    let peak = rms.iter().cloned().fold(0.0, f32::max);
    if peak == 0.0 {
        return x;
    }
    let loud = |r: &&f32| **r > peak * 0.1;
    let (Some(first), Some(last)) = (
        rms.iter().position(|r| loud(&r)),
        rms.iter().rposition(|r| loud(&r)),
    ) else {
        return x;
    };
    let start = first.saturating_sub(3) * frame;
    let end = ((last + 4) * frame).min(x.len());
    &x[start..end]
}

// ---------------------------------------------------------------- pitch

/// Median fundamental frequency of the voiced parts (autocorrelation method).
pub fn median_f0(x: &[f32]) -> Option<f32> {
    let sr = WHISPER_RATE as usize;
    let (frame, hop) = (sr * 40 / 1000, sr * 10 / 1000);
    let (min_lag, max_lag) = (sr / 400, sr / 60); // 60-400 Hz
    if x.len() < frame + max_lag {
        return None;
    }
    let global_rms = (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32).sqrt();
    let mut f0s = Vec::new();
    let mut start = 0;
    while start + frame + max_lag <= x.len() {
        let w = &x[start..start + frame + max_lag];
        let mean = w.iter().sum::<f32>() / w.len() as f32;
        let w: Vec<f32> = w.iter().map(|s| s - mean).collect();
        let rms = (w[..frame].iter().map(|s| s * s).sum::<f32>() / frame as f32).sqrt();
        if rms > 0.5 * global_rms {
            let e0: f32 = w[..frame].iter().map(|s| s * s).sum();
            let r: Vec<f32> = (min_lag..=max_lag)
                .map(|lag| {
                    let num: f32 = (0..frame).map(|i| w[i] * w[i + lag]).sum();
                    let el: f32 = w[lag..lag + frame].iter().map(|s| s * s).sum();
                    num / (e0 * el).sqrt().max(1e-9)
                })
                .collect();
            let best = r.iter().cloned().fold(f32::MIN, f32::max);
            if best > 0.6 {
                // Prefer the shortest period that's nearly as good as the best,
                // which avoids reporting half the true pitch (octave errors).
                let i = r.iter().position(|&v| v >= 0.9 * best).unwrap();
                f0s.push(sr as f32 / (min_lag + i) as f32);
            }
        }
        start += hop;
    }
    if f0s.len() < 8 {
        return None;
    }
    f0s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Some(f0s[f0s.len() / 2])
}

pub fn gender_from_f0(f0: Option<f32>) -> Gender {
    match f0 {
        Some(f) if f < MALE_BELOW_HZ => Gender::Male,
        Some(f) if f > FEMALE_ABOVE_HZ => Gender::Female,
        _ => Gender::Unknown,
    }
}

// ---------------------------------------------------------------- enrollment

const WAKE_REPEATS: usize = 8;

/// Mix of long sentences and the kind of short commands you'll actually give.
const ENROLL_SENTENCES: &[&str] = &[
    "Jarvis, what time is it?",
    "Open the project folder and run the tests for me, please.",
    "Jarvis, how much free space is left on my disk?",
    "Thanks, that's all.",
    "The quick brown fox jumps over the lazy dog near the riverbank.",
    "Jarvis, what's the weather like tomorrow?",
    "Read me the last three lines of the build log.",
    "Never mind.",
    "Every morning I make coffee before I start writing code.",
    "Jarvis, check whether my internet connection is working.",
    "Remind me to finish the assignment before Friday.",
    "Numbers like seventeen, forty two and nine hundred sound different.",
];

/// `jarvis --enroll`: record the owner's voice and save the voiceprints.
pub fn enroll(cli: &Cli) -> Result<()> {
    let ex = extractor(&cli.speaker_model)?;
    let mic = Mic::open(cli.input_device.as_deref())?;
    let mut seg = Segmenter::new(mic.rate, cli.vad_threshold);

    println!(
        "Voice enrollment. Speak in your normal voice, from where you usually sit, with the mic\n\
         you'll use day to day. Pause after each item until it says \"ok\".\n"
    );

    println!(
        "Part 1 of 2: say \"Jarvis\" on its own, {WAKE_REPEATS} times, the way you'd call him.\n"
    );
    let mut wake = Vec::new();
    for i in 0..WAKE_REPEATS {
        let prompt = format!("[{}/{WAKE_REPEATS}]  \"Jarvis\"", i + 1);
        wake.push(record_sample(&ex, &mic, &mut seg, &prompt, 0.25)?);
    }

    println!("\nPart 2 of 2: read each line aloud.\n");
    let mut sentences = Vec::new();
    for (i, s) in ENROLL_SENTENCES.iter().enumerate() {
        let prompt = format!("[{}/{}]  \"{s}\"", i + 1, ENROLL_SENTENCES.len());
        sentences.push(record_sample(&ex, &mic, &mut seg, &prompt, 0.4)?);
    }

    let wake_print = make_print(&wake.iter().map(|s| s.0.clone()).collect::<Vec<_>>());
    let sentence_print = make_print(&sentences.iter().map(|s| s.0.clone()).collect::<Vec<_>>());
    let print = Voiceprint {
        version: VOICEPRINT_VERSION,
        model: cli
            .speaker_model
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
        sentence: sentence_print,
        wake: wake_print,
    };
    if let Some(dir) = cli.voiceprint.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&cli.voiceprint, serde_json::to_string_pretty(&print)?)
        .with_context(|| format!("writing {}", cli.voiceprint.display()))?;

    let mut f0s: Vec<f32> = wake.iter().chain(&sentences).filter_map(|s| s.1).collect();
    f0s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let show = |name: &str, p: &Print| {
        println!(
            "  {name}: consistency avg {:.2}, worst {:.2} -> threshold {:.2}",
            p.loo_avg, p.loo_min, p.threshold
        )
    };
    println!("\nSaved voiceprint to {}", cli.voiceprint.display());
    show("\"Jarvis\" ", &print.wake);
    show("sentences", &print.sentence);
    println!(
        "  your median pitch: {}",
        f0s.get(f0s.len() / 2)
            .map(|f| format!("{f:.0} Hz"))
            .unwrap_or_else(|| "?".into())
    );
    if print.wake.loo_min < 0.4 || print.sentence.loo_min < 0.4 {
        println!(
            "  Some samples didn't match the rest well (noise? a cough? different distance?).\n  \
             It will still work, but re-running enrollment somewhere quieter would make it stricter."
        );
    }
    Ok(())
}

/// Record one sample; returns its embedding and pitch.
fn record_sample(
    ex: &SpeakerEmbeddingExtractor,
    mic: &Mic,
    seg: &mut Segmenter,
    prompt: &str,
    min_secs: f32,
) -> Result<(Vec<f32>, Option<f32>)> {
    loop {
        println!("{prompt}");
        mic.drain();
        seg.reset();
        let Some(audio) = next_utterance(mic, seg, Duration::from_secs(20)) else {
            println!("   (didn't hear anything; again please)");
            continue;
        };
        let speech = trim_silence(&audio);
        let secs = speech.len() as f32 / WHISPER_RATE as f32;
        if secs < min_secs {
            println!("   (too short: {secs:.1}s; again please)");
            continue;
        }
        let Some(emb) = embed(ex, speech) else {
            println!("   (couldn't process that; again please)");
            continue;
        };
        println!("   ok ({secs:.1}s)");
        return Ok((emb, median_f0(speech)));
    }
}

fn make_print(samples: &[Vec<f32>]) -> Print {
    let mean_of = |items: &mut dyn Iterator<Item = &Vec<f32>>| {
        let mut m = vec![0.0f32; samples[0].len()];
        for s in items {
            m.iter_mut().zip(s).for_each(|(a, x)| *a += x);
        }
        normalize(&mut m);
        m
    };
    let embedding = mean_of(&mut samples.iter());
    let loo: Vec<f32> = (0..samples.len())
        .map(|i| {
            let others = mean_of(
                &mut samples
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i)
                    .map(|(_, s)| s),
            );
            cosine(&samples[i], &others)
        })
        .collect();
    let loo_min = loo.iter().cloned().fold(f32::MAX, f32::min);
    let loo_avg = loo.iter().sum::<f32>() / loo.len() as f32;
    Print {
        embedding,
        // A little below your least typical sample; never so low that
        // strangers pass, never so high that you're locked out.
        threshold: (loo_min - 0.1).clamp(0.3, 0.7),
        samples: samples.len(),
        loo_min,
        loo_avg,
    }
}

fn next_utterance(mic: &Mic, seg: &mut Segmenter, timeout: Duration) -> Option<Vec<f32>> {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if let Ok(chunk) = mic.rx.recv_timeout(Duration::from_millis(200))
            && let Some(u) = seg.push(&chunk).into_iter().next()
        {
            return Some(u);
        }
    }
    None
}

pub fn default_model() -> PathBuf {
    crate::config::data_dir().join("models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f32, secs: f32) -> Vec<f32> {
        let n = (WHISPER_RATE as f32 * secs) as usize;
        (0..n)
            .map(|i| {
                let t = i as f32 / WHISPER_RATE as f32;
                // A few harmonics, like a voice.
                (0.5 * (2.0 * std::f32::consts::PI * hz * t).sin()
                    + 0.3 * (4.0 * std::f32::consts::PI * hz * t).sin()
                    + 0.2 * (6.0 * std::f32::consts::PI * hz * t).sin())
                    * 0.3
            })
            .collect()
    }

    #[test]
    fn pitch_estimates() {
        for hz in [100.0, 120.0, 210.0, 250.0] {
            let f = median_f0(&tone(hz, 1.0)).unwrap();
            assert!((f - hz).abs() / hz < 0.05, "{hz} -> {f}");
        }
        assert_eq!(gender_from_f0(median_f0(&tone(110.0, 1.0))), Gender::Male);
        assert_eq!(gender_from_f0(median_f0(&tone(220.0, 1.0))), Gender::Female);
        assert_eq!(gender_from_f0(Some(160.0)), Gender::Unknown);
    }

    #[test]
    fn trims_silence() {
        let mut x = vec![0.0f32; 16000];
        x.extend(tone(120.0, 0.5));
        x.extend(vec![0.0f32; 16000]);
        let t = trim_silence(&x);
        let secs = t.len() as f32 / 16000.0;
        assert!((0.5..0.8).contains(&secs), "{secs}");
    }

    #[test]
    fn templates() {
        assert_eq!(address("Yes, {sir}?", Some("ma'am")), "Yes, ma'am?");
        assert_eq!(address("Yes, {sir}?", None), "Yes?");
        assert_eq!(address("Very well, {sir}.", None), "Very well.");
    }
}
