//! Jarvis's memory files and the rules around them.
//!
//! * `memory.md`: the model's curated long-term memory, included in full in
//!   every request from Hashyy. Only the model writes it (memory_note /
//!   memory_edit): it decides what's worth keeping and condenses old
//!   material. It may not delete the file.
//! * `memory-archive.md` (optional, made by the model): older details that
//!   aren't loaded automatically; searched when asked about the past.
//! * `ollama.jsonl`: notes and fixes from network-repair mode. Append-only
//!   (through Jarvis's `remember`/`run_fix` tools), read-only otherwise.
//! * `guest_flags.jsonl` (next to the history dir): guest requests to report
//!   to Hashyy. Written and emptied by Jarvis; read-only for the model.
//!
//! The current conversation (last few exchanges) is kept in RAM by `main`.
//!
//! The model's shell runs with the user's permissions, so the sandbox blocks
//! deleting files it didn't create and writing the protected files.
//! [`Guard`] additionally repairs any violation after each run.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::{DateTime, FixedOffset};
use serde_json::{Value, json};

use crate::voice_id::Gender;

const MEMORY_TEMPLATE: &str = "# Jarvis memory

## Hashyy

## People

## Preferences

## Ongoing

## Log
";

pub struct History {
    pub memory: PathBuf,
    pub archive: PathBuf,
    pub ollama: PathBuf,
    pub flags: PathBuf,
    /// Pending timers and reminders (see reminders.rs).
    pub reminders: PathBuf,
}

/// A guest request flagged as worth telling Hashyy about.
pub struct GuestNote {
    pub what: String,
    pub gender: Gender,
    pub at: DateTime<FixedOffset>,
    line: String,
}

impl History {
    pub fn open(dir: &Path) -> Result<Self> {
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let h = History {
            memory: dir.join("memory.md"),
            archive: dir.join("memory-archive.md"),
            ollama: dir.join("ollama.jsonl"),
            flags: dir.parent().unwrap_or(dir).join("guest_flags.jsonl"),
            reminders: dir.parent().unwrap_or(dir).join("reminders.json"),
        };
        // Start from the Claude version's memory (copied, so that version
        // keeps working if it's still installed).
        for (old, new) in [("claude.md", &h.memory), ("claude-archive.md", &h.archive)] {
            let old = dir.join(old);
            if !new.exists() && old.is_file() {
                fs::copy(&old, new).with_context(|| format!("copying {}", old.display()))?;
            }
        }
        if !h.memory.exists() {
            let mut template = MEMORY_TEMPLATE.to_string();
            // One-time migration from the old log-everything format.
            let old = dir.join("claude.jsonl");
            if old.is_file() {
                let renamed = dir.join("claude-old-log.jsonl");
                fs::rename(&old, &renamed)?;
                template += &format!(
                    "\n## To do\n- One-time: distill the old full conversation log at {} into this memory \
                     (keep what's worth remembering, in this format), then delete this section.\n",
                    renamed.display()
                );
            }
            fs::write(&h.memory, template)?;
        }
        ensure_file(&h.ollama)?;
        Ok(h)
    }

    pub fn memory_text(&self) -> String {
        fs::read_to_string(&self.memory).unwrap_or_default()
    }

    /// Ollama's own log: notes it chose to remember, and fixes it applied.
    pub fn append_ollama(&self, role: &str, text: &str, mode: &str) -> Result<()> {
        ensure_file(&self.ollama)?;
        let v = json!({
            "ts": now(),
            "role": role,
            "text": text,
            "mode": mode,
        });
        append_line(&self.ollama, &v.to_string())
    }

    /// Last `n` non-empty lines of a file, at most `max_chars` in total.
    pub fn tail(path: &Path, n: usize, max_chars: usize) -> String {
        let Ok(s) = fs::read_to_string(path) else {
            return String::new();
        };
        let lines: Vec<&str> = s.lines().filter(|l| !l.trim().is_empty()).collect();
        let mut out: Vec<&str> = Vec::new();
        let mut total = 0;
        for l in lines.iter().rev().take(n) {
            total += l.len() + 1;
            if total > max_chars {
                break;
            }
            out.push(l);
        }
        out.reverse();
        out.join("\n")
    }

    // ------------------------------------------------------------ guest flags

    pub fn add_flag(&self, flag: &str, gender: Gender, request: &str) {
        let v = json!({
            "ts": now(),
            "guest_gender": gender.name(),
            "request": request,
            "flag": flag,
        });
        let _ = append_line(&self.flags, &v.to_string());
    }

    /// Flagged guest requests not yet reported, oldest first. Lines need
    /// "ts" and "flag"; "guest_gender" is optional. Hand-written lines work.
    pub fn pending_flags(&self) -> Vec<GuestNote> {
        let text = fs::read_to_string(&self.flags).unwrap_or_default();
        let mut notes: Vec<GuestNote> = text
            .lines()
            .filter_map(|line| {
                let v: Value = serde_json::from_str(line).ok()?;
                let what = v["flag"].as_str()?.trim().to_string();
                let at = DateTime::parse_from_rfc3339(v["ts"].as_str()?).ok()?;
                let gender = match v["guest_gender"].as_str() {
                    Some("male") => Gender::Male,
                    Some("female") => Gender::Female,
                    _ => Gender::Unknown,
                };
                (!what.is_empty()).then(|| GuestNote {
                    what,
                    gender,
                    at,
                    line: line.to_string(),
                })
            })
            .collect();
        notes.sort_by_key(|n| n.at);
        notes
    }

    /// Drop reported notes from the flags file (anything added meanwhile stays).
    pub fn clear_flags(&self, reported: &[GuestNote]) {
        let text = fs::read_to_string(&self.flags).unwrap_or_default();
        let keep: Vec<&str> = text
            .lines()
            .filter(|l| !l.trim().is_empty() && !reported.iter().any(|n| n.line == *l))
            .collect();
        let mut out = keep.join("\n");
        if !out.is_empty() {
            out.push('\n');
        }
        let _ = fs::write(&self.flags, out);
    }

    pub fn guard(&self) -> Guard {
        Guard {
            memory: self.memory.clone(),
            memory_snapshot: fs::read(&self.memory).unwrap_or_default(),
            protected: [&self.ollama, &self.flags]
                .iter()
                .map(|p| (p.to_path_buf(), fs::read(p).ok()))
                .collect(),
        }
    }
}

/// Snapshot taken before the model runs.
pub struct Guard {
    memory: PathBuf,
    memory_snapshot: Vec<u8>,
    protected: Vec<(PathBuf, Option<Vec<u8>>)>,
}

impl Guard {
    /// Undo anything the model wasn't allowed to do. Returns what was repaired.
    pub fn enforce(self) -> Vec<String> {
        let mut repaired = Vec::new();
        // Deleting (or replacing with a non-file) the memory is forbidden:
        // put the last known contents back. Editing/overwriting is allowed.
        if !self.memory.is_file() {
            if self.memory.is_dir() {
                let _ = fs::remove_dir_all(&self.memory);
            }
            if fs::write(&self.memory, &self.memory_snapshot).is_ok() {
                repaired.push("memory.md was deleted; restored it".into());
            }
        }
        // Read-only files for the model.
        for (path, before) in self.protected {
            let now = fs::read(&path).ok();
            if now != before {
                if path.is_dir() {
                    let _ = fs::remove_dir_all(&path);
                }
                let restored = match &before {
                    Some(b) => fs::write(&path, b).is_ok(),
                    None => fs::remove_file(&path).is_ok(),
                };
                if restored {
                    repaired.push(format!(
                        "{} was modified by the model; reverted it",
                        path.display()
                    ));
                }
            }
        }
        repaired
    }
}

fn now() -> String {
    chrono::Local::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, false)
}

fn ensure_file(p: &Path) -> Result<()> {
    if !p.exists() {
        fs::write(p, b"").with_context(|| format!("creating {}", p.display()))?;
    }
    Ok(())
}

fn append_line(p: &Path, line: &str) -> Result<()> {
    // Don't glue our entry onto a last line that lacks its newline.
    let needs_nl = fs::read(p)
        .map(|b| !b.is_empty() && !b.ends_with(b"\n"))
        .unwrap_or(false);
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(p)
        .with_context(|| format!("opening {}", p.display()))?;
    if needs_nl {
        f.write_all(b"\n")?;
    }
    writeln!(f, "{line}")?;
    Ok(())
}
