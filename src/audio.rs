//! Microphone capture (cpal) and a simple energy-based utterance segmenter.

use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, channel};

use anyhow::{Context, Result, anyhow, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample};

pub const WHISPER_RATE: u32 = 16_000;

pub fn list_devices() -> Result<()> {
    let host = cpal::default_host();
    let default = host
        .default_input_device()
        .and_then(|d| d.id().ok())
        .map(|i| i.to_string());
    for d in host.input_devices()? {
        let id = d.id().map(|i| i.to_string()).unwrap_or_else(|_| "?".into());
        let desc = d.description().map(|x| x.to_string()).unwrap_or_default();
        let mark = if Some(&id) == default.as_ref() {
            " (default)"
        } else {
            ""
        };
        println!("{id}  {desc}{mark}");
    }
    Ok(())
}

/// A running input stream delivering mono f32 chunks at `rate`.
pub struct Mic {
    _stream: cpal::Stream,
    pub rx: Receiver<Vec<f32>>,
    pub rate: u32,
}

impl Mic {
    pub fn open(wanted: Option<&str>) -> Result<Mic> {
        let host = cpal::default_host();
        let device = match wanted {
            None => host
                .default_input_device()
                .context("no default input device")?,
            Some(w) => {
                let w = w.to_lowercase();
                host.input_devices()?
                    .find(|d| {
                        let id = d.id().map(|i| i.to_string()).unwrap_or_default();
                        let desc = d.description().map(|x| x.to_string()).unwrap_or_default();
                        id.to_lowercase().contains(&w) || desc.to_lowercase().contains(&w)
                    })
                    .ok_or_else(|| anyhow!("no input device matching {w:?} (try --list-devices)"))?
            }
        };
        let config = device.default_input_config()?;
        let rate = config.sample_rate();
        let channels = config.channels() as usize;
        let (tx, rx) = channel();

        macro_rules! build {
            ($t:ty) => {{
                let tx = tx.clone();
                device.build_input_stream(
                    config.clone().into(),
                    move |data: &[$t], _: &_| {
                        let _ = tx.send(to_mono::<$t>(data, channels));
                    },
                    |e| eprintln!("audio stream error: {e}"),
                    None,
                )?
            }};
        }
        let stream = match config.sample_format() {
            SampleFormat::F32 => build!(f32),
            SampleFormat::I16 => build!(i16),
            SampleFormat::I32 => build!(i32),
            SampleFormat::U16 => build!(u16),
            SampleFormat::I8 => build!(i8),
            f => bail!("unsupported sample format {f:?}"),
        };
        stream.play()?;
        Ok(Mic {
            _stream: stream,
            rx,
            rate,
        })
    }

    /// Throw away everything captured so far (e.g. while Jarvis was talking).
    pub fn drain(&self) {
        while self.rx.try_recv().is_ok() {}
    }
}

fn to_mono<T>(data: &[T], channels: usize) -> Vec<f32>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    data.chunks(channels.max(1))
        .map(|f| f.iter().map(|&s| f32::from_sample(s)).sum::<f32>() / f.len() as f32)
        .collect()
}

/// Splits a continuous mono stream into utterances: runs of speech separated
/// by silence. The noise floor adapts, so a fan or hum doesn't count as speech.
pub struct Segmenter {
    rate: u32,
    frame: usize,
    min_threshold: f32,
    noise: f32,
    pending: Vec<f32>,
    preroll: VecDeque<f32>,
    current: Vec<f32>,
    in_speech: bool,
    loud_frames: usize,
    silent_frames: usize,
}

impl Segmenter {
    const PREROLL_MS: usize = 300;
    const START_FRAMES: usize = 3; // 90 ms of speech starts an utterance
    const END_SILENCE_MS: usize = 900;
    const MIN_MS: usize = 350;
    const MAX_MS: usize = 25_000;

    pub fn new(rate: u32, min_threshold: f32) -> Self {
        Segmenter {
            rate,
            frame: (rate as usize * 30 / 1000).max(1),
            min_threshold,
            noise: min_threshold / 3.0,
            pending: Vec::new(),
            preroll: VecDeque::new(),
            current: Vec::new(),
            in_speech: false,
            loud_frames: 0,
            silent_frames: 0,
        }
    }

    pub fn reset(&mut self) {
        self.pending.clear();
        self.preroll.clear();
        self.current.clear();
        self.in_speech = false;
        self.loud_frames = 0;
        self.silent_frames = 0;
    }

    fn ms(&self, samples: usize) -> usize {
        samples * 1000 / self.rate as usize
    }

    /// Feed samples; returns finished utterances, resampled to 16 kHz.
    pub fn push(&mut self, samples: &[f32]) -> Vec<Vec<f32>> {
        self.pending.extend_from_slice(samples);
        let mut done = Vec::new();
        while self.pending.len() >= self.frame {
            let frame: Vec<f32> = self.pending.drain(..self.frame).collect();
            let rms = (frame.iter().map(|s| s * s).sum::<f32>() / frame.len() as f32).sqrt();
            let threshold = (self.noise * 3.0).max(self.min_threshold);
            let loud = rms > threshold;

            if self.in_speech {
                self.current.extend_from_slice(&frame);
                if loud {
                    self.silent_frames = 0;
                } else {
                    self.silent_frames += 1;
                }
                let silence_ms = self.ms(self.silent_frames * self.frame);
                if silence_ms >= Self::END_SILENCE_MS || self.ms(self.current.len()) >= Self::MAX_MS
                {
                    let utt = std::mem::take(&mut self.current);
                    self.in_speech = false;
                    self.silent_frames = 0;
                    self.loud_frames = 0;
                    if self.ms(utt.len()) >= Self::MIN_MS + Self::END_SILENCE_MS {
                        done.push(resample(&utt, self.rate, WHISPER_RATE));
                    }
                }
            } else {
                if loud {
                    self.loud_frames += 1;
                } else {
                    self.loud_frames = 0;
                    // Track the noise floor only during silence.
                    self.noise = 0.95 * self.noise + 0.05 * rms;
                }
                self.preroll.extend(frame.iter().copied());
                let max_pre = self.rate as usize * Self::PREROLL_MS / 1000;
                while self.preroll.len() > max_pre {
                    self.preroll.pop_front();
                }
                if self.loud_frames >= Self::START_FRAMES {
                    self.in_speech = true;
                    self.current = self.preroll.drain(..).collect();
                    self.silent_frames = 0;
                }
            }
        }
        done
    }
}

/// Simple resampler: box-filter averaging when downsampling (cheap
/// anti-aliasing), linear interpolation when upsampling. Good enough for
/// speech recognition.
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    let ratio = from as f64 / to as f64;
    let out_len = (input.len() as f64 / ratio) as usize;
    if ratio > 1.0 {
        return (0..out_len)
            .map(|i| {
                let a = (i as f64 * ratio) as usize;
                let b = (((i + 1) as f64 * ratio) as usize).clamp(a + 1, input.len());
                input[a..b].iter().sum::<f32>() / (b - a) as f32
            })
            .collect();
    }
    (0..out_len)
        .map(|i| {
            let pos = i as f64 * ratio;
            let idx = pos as usize;
            let frac = (pos - idx as f64) as f32;
            let a = input[idx];
            let b = *input.get(idx + 1).unwrap_or(&a);
            a + (b - a) * frac
        })
        .collect()
}
