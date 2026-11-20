mod audio;
mod claude;
mod config;
mod forced;
mod history;
mod net;
mod ollama;
mod sandbox;
mod speech;
mod stt;
mod tools;
mod voice_id;

use std::io::BufRead;
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant};

use anyhow::Result;
use clap::Parser;

use config::Cli;
use history::History;
use net::Route;
use speech::Voice;
use stt::Wake;
use tools::Mode;
use voice_id::{Gender, Speaker, VoiceId, address};

struct Jarvis {
    cli: Cli,
    history: History,
    voice: Voice,
    voice_id: Option<VoiceId>,
    /// Who Jarvis is talking to right now. Starts as Hashyy.
    speaker: Speaker,
    /// The last few exchanges, so follow-ups make sense. RAM only: what's
    /// worth keeping long-term is up to Claude's memory file.
    recent: std::collections::VecDeque<Turn>,
}

struct Turn {
    at: Instant,
    who: Speaker,
    request: String,
    reply: String,
}

/// How many exchanges, and how far back, count as "the current conversation".
const RECENT_TURNS: usize = 6;
const RECENT_MAX_AGE: Duration = Duration::from_secs(30 * 60);

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some(sandbox::HELPER_ARG) {
        sandbox::helper_main(&args[2..]);
    }
    let cli = Cli::parse();
    if cli.list_devices {
        return audio::list_devices();
    }
    if cli.enroll {
        return voice_id::enroll(&cli);
    }

    let history = History::open(&cli.history_dir)?;
    let voice = Voice::new(&cli)?;
    let mut j = Jarvis {
        cli: cli.clone(),
        history,
        voice,
        voice_id: None,
        speaker: parse_speaker(&cli.as_speaker).unwrap_or(Speaker::Me),
        recent: Default::default(),
    };

    if cli.text {
        eprintln!(
            "JARVIS text mode: type a request and press Enter (Ctrl-D quits).\n\
             Start a line with @me, @guest, @guest-male or @guest-female to simulate who says \"Jarvis, ...\"."
        );
        for line in std::io::stdin().lock().lines() {
            let line = line?;
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            match line
                .strip_prefix('@')
                .and_then(|l| l.split_once(' ').or(Some((l, ""))))
            {
                Some((who, rest)) if parse_speaker(who).is_some() => {
                    let who = parse_speaker(who).unwrap();
                    match stt::wake(rest) {
                        Wake::Command(c) => j.on_wake(who, Some(&c)),
                        Wake::Alone => j.on_wake(who, None),
                        Wake::None if rest.is_empty() => j.on_wake(who, None),
                        Wake::None => j.on_wake(who, Some(rest)),
                    }
                }
                _ => j.handle(line),
            }
        }
        return Ok(());
    }

    whisper_rs::install_logging_hooks(); // keep whisper.cpp's logs off the terminal
    let stt = stt::Stt::load(&cli.whisper_model, cli.whisper_threads)?;
    j.voice_id = VoiceId::load(&cli);
    let mic = audio::Mic::open(cli.input_device.as_deref())?;
    let mut seg = audio::Segmenter::new(mic.rate, cli.vad_threshold);
    eprintln!(
        "Listening at {} Hz. Say \"Jarvis\" followed by a request.",
        mic.rate
    );
    j.voice.say("Jarvis online.");
    mic.drain();

    let follow_up_window = Duration::from_secs_f32(cli.follow_up_secs);
    let mut awaiting: Option<Instant> = None;
    loop {
        let chunk = match mic.rx.recv_timeout(Duration::from_millis(250)) {
            Ok(c) => c,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => anyhow::bail!("audio stream closed"),
        };
        for utterance in seg.push(&chunk) {
            let text = match stt.transcribe(&utterance) {
                Ok(t) if !t.is_empty() => t,
                Ok(_) => continue,
                Err(e) => {
                    eprintln!("stt error: {e:#}");
                    continue;
                }
            };
            eprintln!("heard: {text}");

            // The speaker is identified only when "Jarvis" is said. Follow-ups
            // (after "Jarvis" alone, or after a reply) belong to the same person.
            let follow_up = awaiting.take().is_some_and(|d| Instant::now() < d);
            match stt::wake(&text) {
                Wake::Command(c) => {
                    let who = j.identify(&utterance);
                    j.on_wake(who, Some(&c));
                }
                Wake::Alone => {
                    let who = j.identify(&utterance);
                    j.on_wake(who, None);
                }
                Wake::None if follow_up => j.handle(&text),
                Wake::None => continue, // background speech: ignore
            }
            // The window starts once Jarvis has finished speaking.
            awaiting = Some(Instant::now() + follow_up_window);
            // We just spoke and/or worked for a while: everything buffered
            // since then (including our own voice) is stale.
            mic.drain();
            seg.reset();
            break;
        }
    }
}

fn parse_speaker(s: &str) -> Option<Speaker> {
    match s {
        "me" => Some(Speaker::Me),
        "guest" => Some(Speaker::Guest(Gender::Unknown)),
        "guest-male" => Some(Speaker::Guest(Gender::Male)),
        "guest-female" => Some(Speaker::Guest(Gender::Female)),
        _ => None,
    }
}

impl Jarvis {
    /// Speak a phrase template, filling `{sir}` for the current speaker.
    fn say(&mut self, template: &str) {
        let text = address(template, self.speaker.title());
        self.voice.say(&text);
    }

    fn identify(&self, audio: &[f32]) -> Speaker {
        match &self.voice_id {
            Some(v) => v.identify(audio),
            None => Speaker::Me,
        }
    }

    /// "Jarvis" (`command` = None) or "Jarvis, <command>" from `who`.
    fn on_wake(&mut self, who: Speaker, command: Option<&str>) {
        let was_guest = !self.speaker.is_me();
        self.speaker = who;
        match (was_guest, who.is_me(), command) {
            // Hashyy, continuing (or nobody was talking). Anything noted
            // earlier (e.g. before a restart) still gets reported.
            (false, true, None) => {
                let report = self.report("Before anything else, I should mention that");
                self.say(&format!("Yes, {{sir}}?{report}"));
            }
            (false, true, Some(c)) => {
                self.handle(c);
                self.report_after_answer();
            }
            // A guest, after Hashyy (or nobody).
            (false, false, None) => {
                let g = format!("{} I'm Jarvis, Hashyy's assistant.", greeting());
                self.say(&g);
            }
            (false, false, Some(c)) => {
                self.say(&greeting());
                self.handle(c);
            }
            // Hashyy is back after a guest.
            (true, true, None) => {
                let report = self.report("While you were away,");
                self.say(&format!("Welcome back, {{sir}}.{report}"));
            }
            (true, true, Some(c)) => {
                self.say("Welcome back, {sir}.");
                self.handle(c);
                self.report_after_answer();
            }
            // Guest after guest.
            (true, false, None) => self.say("Yes, {sir}?"),
            (true, false, Some(c)) => self.handle(c),
        }
    }

    fn report_after_answer(&mut self) {
        let report = self.report("Also, I wanted to mention that");
        if !report.is_empty() {
            self.say(report.trim_start());
        }
    }

    /// Spoken summary of unreported flagged guest requests from the history
    /// files (empty if none); marks them reported.
    fn report(&mut self, lead: &str) -> String {
        let notes = self.history.pending_flags();
        if notes.is_empty() {
            return String::new();
        }
        let parts: Vec<String> = notes
            .iter()
            .map(|n| {
                let who = match n.gender {
                    Gender::Male => "a man",
                    Gender::Female => "a woman",
                    Gender::Unknown => "someone whose voice I didn't recognise",
                };
                format!(
                    "someone asked me {}. It was {who}, {}",
                    n.what.trim_end_matches('.'),
                    ago(n.at)
                )
            })
            .collect();
        self.history.clear_flags(&notes);
        format!(" {lead} {}.", parts.join(". Also, "))
    }

    fn handle(&mut self, request: &str) {
        eprintln!("request ({}): {request}", self.speaker.tag());
        if let Some(reply) = forced::lookup(request) {
            self.say(reply);
            return;
        }
        let route = match self.cli.force_route.as_deref() {
            Some("claude") => Route::Claude,
            Some("network") => Route::NetworkDown {
                diagnosis: "forced by --force-route".into(),
            },
            Some("claude-down") => Route::ClaudeDown {
                reason: "forced by --force-route".into(),
            },
            _ => net::check(),
        };
        match route {
            Route::Claude => self.via_claude(request, true),
            Route::NetworkDown { diagnosis } => self.repair_network(request, &diagnosis),
            Route::ClaudeDown { reason } => {
                eprintln!("claude unreachable: {reason}");
                self.via_ollama(Mode::ReadOnly, &reason, request);
            }
        }
    }

    /// Split off a model's [[FLAG: ...]] marker; for guests, save it to be
    /// reported to Hashyy later. Returns the text to speak.
    fn take_flag(&self, request: &str, reply: &str) -> String {
        let (text, flag) = split_flag(reply);
        if let (Some(f), Speaker::Guest(gender)) = (flag, self.speaker) {
            eprintln!("noted guest request: {f}");
            self.history.add_flag(&f, gender, request);
        }
        text
    }

    /// The current conversation, for the next prompt.
    fn recent_text(&mut self) -> String {
        self.recent.retain(|t| t.at.elapsed() < RECENT_MAX_AGE);
        // Guests only see their own part of the conversation, not Hashyy's.
        let current = self.speaker;
        self.recent
            .iter()
            .filter(|t| current.is_me() || !t.who.is_me())
            .map(|t| {
                let who = match t.who {
                    Speaker::Me => "Hashyy".to_string(),
                    Speaker::Guest(g) => format!("Guest ({})", g.name()),
                };
                format!(
                    "[{} min ago] {who}: {}\nJarvis: {}",
                    t.at.elapsed().as_secs() / 60,
                    t.request,
                    t.reply
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn remember_turn(&mut self, request: &str, reply: &str) {
        self.recent.push_back(Turn {
            at: Instant::now(),
            who: self.speaker,
            request: request.to_string(),
            reply: reply.to_string(),
        });
        while self.recent.len() > RECENT_TURNS {
            self.recent.pop_front();
        }
    }

    /// `may_repair`: whether a mid-request network failure may start a
    /// repair (false when we're already retrying after one, to avoid loops).
    fn via_claude(&mut self, request: &str, may_repair: bool) {
        let who = self.speaker;
        let recent = self.recent_text();
        let guard = self.history.guard();
        let result = claude::ask(&self.cli, &self.history, request, &who, &recent);
        for msg in guard.enforce() {
            eprintln!("guard: {msg}");
        }
        match result {
            Ok(reply) => {
                let text = self.take_flag(request, &reply);
                self.remember_turn(request, &text);
                self.voice.say(&text);
            }
            Err(e) => {
                eprintln!("claude failed: {e:#}");
                // The connection may have dropped mid-request, so classify again.
                match net::check() {
                    Route::NetworkDown { diagnosis } if may_repair => {
                        self.repair_network(request, &diagnosis)
                    }
                    _ => {
                        self.via_ollama(Mode::ReadOnly, &format!("claude -p failed: {e}"), request);
                    }
                }
            }
        }
    }

    fn repair_network(&mut self, request: &str, diagnosis: &str) {
        eprintln!("network down: {diagnosis}");
        self.say("I've lost the connection, {sir}. Attempting to restore it.");
        if !self.via_ollama(Mode::NetworkRepair, diagnosis, request) {
            return;
        }
        if let Route::Claude = net::check() {
            self.say("Connection restored. Carrying on with your request.");
            self.via_claude(request, false);
        }
    }

    /// Returns false if Ollama itself couldn't be reached.
    fn via_ollama(&mut self, mode: Mode, situation: &str, request: &str) -> bool {
        let who = self.speaker;
        let recent = self.recent_text();
        match ollama::ask(
            &self.cli,
            &self.history,
            mode,
            situation,
            request,
            &who,
            &recent,
        ) {
            Ok(reply) => {
                let text = self.take_flag(request, &reply);
                self.remember_turn(request, &text);
                self.voice.say(&text);
                true
            }
            Err(e) => {
                eprintln!("ollama failed: {e:#}");
                self.voice.say(
                    "I can't reach Claude, and the local model isn't responding either. Is Ollama running?",
                );
                false
            }
        }
    }
}

/// "Good evening, {sir}." for the current time of day.
fn greeting() -> String {
    use chrono::Timelike;
    let hour = chrono::Local::now().hour();
    let part = match hour {
        5..=11 => "Good morning",
        12..=17 => "Good afternoon",
        _ => "Good evening",
    };
    format!("{part}, {{sir}}.")
}

/// Remove `[[FLAG: ...]]` markers from a model reply.
fn split_flag(reply: &str) -> (String, Option<String>) {
    static RE: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"(?s)\[\[\s*FLAG:\s*(.*?)\s*\]\]").unwrap());
    let flags: Vec<String> = RE
        .captures_iter(reply)
        .map(|c| c[1].trim().to_string())
        .filter(|f| !f.is_empty())
        .collect();
    let text = RE.replace_all(reply, "").trim().to_string();
    (text, (!flags.is_empty()).then(|| flags.join("; and ")))
}

/// "about 12 minutes ago"
fn ago(t: chrono::DateTime<chrono::FixedOffset>) -> String {
    let s = (chrono::Local::now().fixed_offset() - t)
        .num_seconds()
        .max(0);
    match s {
        0..=59 => "less than a minute ago".into(),
        60..=119 => "about a minute ago".into(),
        120..=3299 => format!("about {} minutes ago", (s + 30) / 60),
        3300..=5399 => "about an hour ago".into(),
        5400..=86399 => format!("about {} hours ago", (s + 1800) / 3600),
        86400..=172799 => "yesterday".into(),
        _ => format!("{} days ago", s / 86400),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags() {
        let (t, f) = split_flag("Sorry, I can't share that.\n[[FLAG: to read out your emails]]");
        assert_eq!(t, "Sorry, I can't share that.");
        assert_eq!(f.as_deref(), Some("to read out your emails"));
        assert_eq!(split_flag("Hi.").1, None);
    }
}
