mod audio;
mod config;
mod desk;
mod forced;
mod history;
mod net;
mod reminders;
mod ollama;
mod sandbox;
mod speech;
mod stt;
mod tools;
mod voice_id;
mod web;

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
    /// worth keeping long-term is up to the model's memory file.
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
    ollama::warm_up(&cli);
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
        // Read stdin on a thread so due reminders can fire while we wait.
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        std::thread::spawn(move || {
            for line in std::io::stdin().lock().lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        loop {
            j.fire_reminders();
            let line = match rx.recv_timeout(Duration::from_millis(500)) {
                Ok(l) => l,
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => break,
            };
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
        if j.fire_reminders() {
            // Give him a moment to answer ("thanks", "snooze it") without the wake word.
            awaiting = Some(Instant::now() + follow_up_window);
            mic.drain();
            seg.reset();
        }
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

    /// Speak any timers and reminders that are due. They're always for
    /// Hashyy. Returns whether anything was said.
    fn fire_reminders(&mut self) -> bool {
        let due = reminders::take_due(&self.history.reminders);
        for r in &due {
            let late = (chrono::Local::now().fixed_offset() - r.due).num_seconds() > 120;
            let msg = r.message.trim_end_matches(['.', '!']);
            let when = r.due.format("%H:%M");
            let text = match (late, msg.is_empty()) {
                (false, true) => "Excuse me, sir. Your timer is up.".to_string(),
                (false, false) => format!("Excuse me, sir. A reminder: {msg}."),
                (true, true) => format!("Sir, a timer ran out at {when} while I was offline."),
                (true, false) => {
                    format!("Sir, I missed a reminder while I was offline. At {when}: {msg}.")
                }
            };
            eprintln!("reminder #{} due {}", r.id, r.due);
            self.voice.say(&text);
            self.recent.push_back(Turn {
                at: Instant::now(),
                who: Speaker::Me,
                request: format!("(timer #{} went off)", r.id),
                reply: text,
            });
        }
        while self.recent.len() > RECENT_TURNS {
            self.recent.pop_front();
        }
        !due.is_empty()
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
            Some("online") => Route::Online,
            Some("network") => Route::NetworkDown {
                diagnosis: "forced by --force-route".into(),
            },
            _ => net::check(),
        };
        match route {
            Route::Online => {
                self.via_model(request, "The internet connection is working.");
            }
            Route::NetworkDown { diagnosis } => self.repair_network(request, &diagnosis),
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

    fn repair_network(&mut self, request: &str, diagnosis: &str) {
        eprintln!("network down: {diagnosis}");
        self.say("I've lost the connection, {sir}. Attempting to restore it.");
        if !self.run_model(Mode::NetworkRepair, diagnosis, request) {
            return;
        }
        // The model is local, so the request can go ahead either way.
        match net::check() {
            Route::Online => {
                self.say("Connection restored. Carrying on with your request.");
                self.via_model(request, "The internet connection is working.");
            }
            Route::NetworkDown { diagnosis } => {
                self.via_model(
                    request,
                    &format!(
                        "OFFLINE: {diagnosis} web_search and fetch_url won't work. Do what you can without them, and say so if the request needs the internet."
                    ),
                );
            }
        }
    }

    /// Handle a request with full access (Hashyy) or web-only access (guests).
    fn via_model(&mut self, request: &str, situation: &str) {
        if self.speaker.is_me() {
            let guard = self.history.guard();
            self.run_model(Mode::Owner, situation, request);
            for msg in guard.enforce() {
                eprintln!("guard: {msg}");
            }
        } else {
            self.run_model(Mode::Guest, situation, request);
        }
    }

    /// Returns false if the model couldn't be reached.
    fn run_model(&mut self, mode: Mode, situation: &str, request: &str) -> bool {
        let who = self.speaker;
        let recent = self.recent_text();
        let t = Instant::now();
        let result = ollama::ask(
            &self.cli,
            &self.history,
            mode,
            situation,
            request,
            &who,
            &recent,
        );
        eprintln!("({} answered in {:.1}s)", mode.name(), t.elapsed().as_secs_f32());
        match result {
            Ok(reply) => {
                let text = self.take_flag(request, &reply);
                self.remember_turn(request, &text);
                self.voice.say(&text);
                true
            }
            Err(e) => {
                eprintln!("model failed: {e:#}");
                let msg = format!("{e:#}");
                if msg.contains("not found") {
                    self.say("The model isn't installed, {sir}. Run ollama pull for it.");
                } else {
                    self.say("The local model isn't responding, {sir}. Is Ollama running?");
                }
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
