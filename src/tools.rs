//! The model's tools.
//!
//! * Owner mode (Hashyy is talking): a shell, file tools, web tools and
//!   memory tools. Every command and every file write runs under the seccomp
//!   sandbox (`sandbox.rs`), so the model can only delete what it created,
//!   can't touch the protected files and can't gain root.
//! * Guest mode: web tools only, plus an append-only memory note. No access
//!   to Hashyy's files or machine.
//! * Network repair: read-only diagnostics plus allowlisted `nmcli`/`rfkill`
//!   fixes. Each of those is a fixed argv built here, run without a shell,
//!   and any arguments must match a strict pattern.

use std::fs;
use std::io::{Read, Write};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::LazyLock;
use std::thread;
use std::time::{Duration, Instant};

use regex::Regex;
use serde_json::{Value, json};

use crate::config::home;
use crate::desk;
use crate::reminders;
use crate::history::History;
use crate::net;
use crate::sandbox::Policy;
use crate::web;

const MAX_READ: usize = 12 * 1024;
const MAX_CMD_OUT: usize = 6 * 1024;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// Hashyy is talking: full (sandboxed) access.
    Owner,
    /// A guest is talking: web only.
    Guest,
    /// The connection is down. Diagnostics and allowlisted fixes.
    NetworkRepair,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Owner => "owner",
            Mode::Guest => "guest",
            Mode::NetworkRepair => "network-repair",
        }
    }
}

/// What a tool call may use.
pub struct Ctx<'a> {
    pub mode: Mode,
    /// Whether the speaker is a guest (matters in network-repair mode too).
    pub guest: bool,
    pub history: &'a History,
    pub policy: Policy,
    pub cmd_timeout: Duration,
}

const DIAGNOSTICS: &[(&str, &str)] = &[
    ("ip_addr", "Interfaces and their IP addresses"),
    ("ip_route", "Routing table (is there a default route?)"),
    ("ip_link", "Link state of every interface"),
    (
        "nm_general",
        "NetworkManager overall state and connectivity",
    ),
    ("nm_devices", "NetworkManager device status"),
    ("nm_connections", "Saved NetworkManager connection profiles"),
    ("wifi_list", "Visible Wi-Fi networks"),
    ("rfkill", "Radio kill switches (is Wi-Fi blocked?)"),
    ("dns_status", "systemd-resolved DNS status"),
    ("resolv_conf", "Contents of /etc/resolv.conf"),
    ("nm_log", "Last 40 NetworkManager journal lines"),
    ("ping", "Ping a host 3 times (arg: hostname or IP)"),
];

const FIXES: &[(&str, &str)] = &[
    ("wifi_on", "Turn the Wi-Fi radio on (nmcli radio wifi on)"),
    (
        "rfkill_unblock_wifi",
        "Soft-unblock Wi-Fi (rfkill unblock wifi)",
    ),
    ("networking_on", "Enable NetworkManager networking"),
    (
        "restart_networking",
        "Turn NetworkManager networking off and on again",
    ),
    ("wifi_rescan", "Rescan for Wi-Fi networks"),
    (
        "device_connect",
        "Connect a device (arg: interface name, e.g. wlan0)",
    ),
    (
        "connection_up",
        "Activate a saved connection profile (arg: profile name)",
    ),
    (
        "device_reconnect",
        "Disconnect then reconnect a device (arg: interface name)",
    ),
];

static SAFE_ARG: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9 _.:@()\-]{0,63}$").unwrap());


pub fn schemas(mode: Mode, guest: bool) -> Value {
    let web_tools = || {
        vec![
            tool(
                "web_search",
                "Search the web. Returns titles, URLs and short snippets. Use it for anything current or anything you aren't sure about.",
                json!({"query": {"type": "string", "description": "A few keywords"}}),
                &["query"],
            ),
            tool(
                "fetch_url",
                "Read a web page as plain text (about 5000 characters at a time).",
                json!({
                    "url": {"type": "string"},
                    "offset": {"type": "integer", "description": "Character offset to continue reading from (default 0)"}
                }),
                &["url"],
            ),
        ]
    };
    let read_tools = || {
        vec![
            tool(
                "read_file",
                "Read a text file (12 KB at a time). `~` means the home directory.",
                json!({
                    "path": {"type": "string"},
                    "offset": {"type": "integer", "description": "Byte offset to continue reading from (default 0)"}
                }),
                &["path"],
            ),
            tool(
                "list_dir",
                "List a directory.",
                json!({"path": {"type": "string"}}),
                &["path"],
            ),
        ]
    };
    let everyday = || {
        vec![
            tool(
                "weather",
                "Current weather and a 3-day forecast. Leave place empty for where Hashyy is right now.",
                json!({"place": {"type": "string", "description": "City name, or empty for the current location"}}),
                &[],
            ),
            tool(
                "calculate",
                "Exact calculator: arithmetic, percentages, unit and currency conversion (e.g. \"15% of 240\", \"5 miles to km\", \"100 EUR to PLN\"). Always use it instead of doing math yourself.",
                json!({"expression": {"type": "string"}}),
                &["expression"],
            ),
        ]
    };
    let mut tools = Vec::new();
    match mode {
        Mode::Owner => {
            tools.push(tool(
                "bash",
                "Run a bash command as Hashyy's normal user (no root) in his home directory and get its output. Non-interactive: never run editors, pagers or anything waiting for input.",
                json!({"command": {"type": "string"}}),
                &["command"],
            ));
            tools.extend(read_tools());
            tools.push(tool(
                "write_file",
                "Create a file, or overwrite it, with the given content. Parent directories are created as needed.",
                json!({"path": {"type": "string"}, "content": {"type": "string"}}),
                &["path", "content"],
            ));
            tools.push(tool(
                "edit_file",
                "Replace one exact piece of text in a file. `old` must appear exactly once.",
                json!({
                    "path": {"type": "string"},
                    "old": {"type": "string", "description": "Exact text to replace"},
                    "new": {"type": "string", "description": "Replacement text (empty to delete)"}
                }),
                &["path", "old", "new"],
            ));
            tools.extend(web_tools());
            tools.extend(everyday());
            tools.push(tool(
                "timer",
                "Timers and reminders: Jarvis speaks the message when it's due. set needs minutes (a delay) OR at (a clock time like \"17:30\" or \"tomorrow 8:00\"). list shows pending ones, cancel removes one by id.",
                json!({
                    "action": {"type": "string", "enum": ["set", "list", "cancel"]},
                    "minutes": {"type": "number", "description": "Delay in minutes, for set"},
                    "at": {"type": "string", "description": "Clock time, for set"},
                    "message": {"type": "string", "description": "What to remind him of (empty for a plain timer)"},
                    "id": {"type": "integer", "description": "For cancel"}
                }),
                &["action"],
            ));
            tools.push(tool(
                "system",
                "The laptop's state. status: battery, CPU load and temperature, RAM, disk space, GPU, uptime. processes: what's using the most CPU and memory.",
                json!({"action": {"type": "string", "enum": ["status", "processes"]}}),
                &["action"],
            ));
            tools.push(tool(
                "open",
                "Show something on Hashyy's screen and bring it to the front. Fill exactly one field: website for any web page (\"youtube.com\", \"github.com/trending\"), path for a file or folder, app for an installed program (\"spotify\", \"files\", \"terminal\"). To show a site, always use website, never app.",
                json!({
                    "website": {"type": "string", "description": "Domain or URL, e.g. youtube.com"},
                    "path": {"type": "string", "description": "File or folder, e.g. ~/Downloads"},
                    "app": {"type": "string", "description": "Installed app name"}
                }),
                &[],
            ));
            tools.push(tool(
                "media",
                "Control music/video playback and the volume. value: percent for set_volume, step for volume_up/volume_down (default 10).",
                json!({
                    "action": {"type": "string", "enum": ["play", "pause", "toggle", "next", "previous", "stop", "now_playing", "volume", "volume_up", "volume_down", "set_volume", "mute", "unmute"]},
                    "value": {"type": "number"}
                }),
                &["action"],
            ));
            tools.push(tool(
                "get_location",
                "Find out where Hashyy is right now (city, region, country, coordinates, time zone), from his public IP address. Use it for \"where am I\", and before anything that depends on his location, like local weather or places nearby.",
                json!({}),
                &[],
            ));
            tools.push(tool(
                "memory_note",
                "Save a short note to your long-term memory under a section (Hashyy, People, Preferences, Ongoing, Log, or a new one). Log notes get today's date automatically.",
                json!({
                    "section": {"type": "string"},
                    "note": {"type": "string", "description": "One terse line"}
                }),
                &["section", "note"],
            ));
            tools.push(tool(
                "memory_edit",
                "Change or remove text in your long-term memory, to correct or condense notes. `old` must appear exactly once.",
                json!({
                    "old": {"type": "string"},
                    "new": {"type": "string", "description": "Replacement (empty to delete)"}
                }),
                &["old", "new"],
            ));
        }
        Mode::Guest => {
            tools.extend(web_tools());
            tools.extend(everyday());
            tools.push(tool(
                "memory_note",
                "Note a guest interaction worth remembering in your long-term memory (who: guest and gender; what they asked).",
                json!({"note": {"type": "string", "description": "One terse line"}}),
                &["note"],
            ));
        }
        Mode::NetworkRepair => {
            if !guest {
                tools.extend(read_tools());
            }
            let diag_names: Vec<&str> = DIAGNOSTICS.iter().map(|d| d.0).collect();
            let diag_desc: String = DIAGNOSTICS
                .iter()
                .map(|(n, d)| format!("{n}: {d}"))
                .collect::<Vec<_>>()
                .join("; ");
            let fix_names: Vec<&str> = FIXES.iter().map(|f| f.0).collect();
            let fix_desc: String = FIXES
                .iter()
                .map(|(n, d)| format!("{n}: {d}"))
                .collect::<Vec<_>>()
                .join("; ");
            tools.push(tool(
                "diagnose",
                &format!("Run a read-only network diagnostic. Options: {diag_desc}"),
                json!({
                    "name": {"type": "string", "enum": diag_names},
                    "arg": {"type": "string", "description": "Only for ping"}
                }),
                &["name"],
            ));
            tools.push(tool(
                "check_connectivity",
                "Test whether the internet is reachable right now.",
                json!({}),
                &[],
            ));
            tools.push(tool(
                "remember",
                "Append a short note to the network log (ollama.jsonl), e.g. the cause and the fix.",
                json!({"note": {"type": "string"}}),
                &["note"],
            ));
            tools.push(tool(
                "run_fix",
                &format!(
                    "Apply one allowlisted, non-root network fix. Only use when diagnostics justify it. Options: {fix_desc}"
                ),
                json!({
                    "name": {"type": "string", "enum": fix_names},
                    "arg": {"type": "string", "description": "Interface or profile name, when required"}
                }),
                &["name"],
            ));
        }
    }
    Value::Array(tools)
}

fn tool(name: &str, desc: &str, props: Value, required: &[&str]) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}
        }
    })
}

/// Execute a tool call. Every result, including errors, is returned as text
/// for the model to read. Tools not offered in the current mode are refused.
pub fn call(ctx: &Ctx, name: &str, args: &Value) -> String {
    let s = |k: &str| match args.get(k) {
        Some(Value::String(v)) => v.clone(),
        Some(Value::Null) | None => String::new(),
        Some(v) => v.to_string(),
    };
    let n = |k: &str| match args.get(k) {
        Some(Value::Number(v)) => v.as_u64().unwrap_or(0) as usize,
        Some(Value::String(v)) => v.trim().parse().unwrap_or(0),
        _ => 0,
    };
    let f = |k: &str| match args.get(k) {
        Some(Value::Number(v)) => v.as_f64(),
        Some(Value::String(v)) => v.trim().trim_end_matches('%').parse().ok(),
        _ => None,
    };
    let offered = schemas(ctx.mode, ctx.guest)
        .as_array()
        .is_some_and(|a| a.iter().any(|t| t["function"]["name"] == name));
    if !offered {
        return format!("error: the tool {name} isn't available here");
    }
    let h = ctx.history;
    match name {
        "bash" => run_sandboxed(ctx, &["bash", "-c", &s("command")], None),
        "read_file" => read_file_at(s("path").trim(), n("offset")),
        "list_dir" => list_dir(s("path").trim()),
        "write_file" => write_file(ctx, s("path").trim(), &s("content")),
        "edit_file" => edit_file(ctx, s("path").trim(), &s("old"), &s("new")),
        "web_search" => web::search(&s("query")),
        "fetch_url" => web::fetch(&s("url"), n("offset")),
        "get_location" => web::location(),
        "weather" => web::weather(&s("place")),
        "calculate" => desk::calculate(&s("expression")),
        "system" => desk::system(s("action").trim()),
        "open" => {
            let (w, p, a, t) = (s("website"), s("path"), s("app"), s("target"));
            if !w.trim().is_empty() {
                desk::open(desk::Open::Website(&w))
            } else if !p.trim().is_empty() {
                desk::open(desk::Open::Path(&p))
            } else if !a.trim().is_empty() {
                desk::open(desk::Open::App(&a))
            } else if !t.trim().is_empty() {
                desk::open(desk::Open::Guess(&t))
            } else {
                "error: fill one of website, path or app".into()
            }
        }
        "media" => desk::media(s("action").trim(), f("value")),
        "timer" => timer(h, s("action").trim(), f("minutes"), &s("at"), &s("message"), n("id")),
        "memory_note" => {
            let section = if ctx.mode == Mode::Guest {
                "Guests".to_string()
            } else {
                s("section")
            };
            memory_note(h, &section, &s("note"), ctx.mode == Mode::Guest)
        }
        "memory_edit" => memory_edit(h, &s("old"), &s("new")),
        "diagnose" => diagnose(s("name").trim(), s("arg").trim()),
        "check_connectivity" => net::describe(),
        "remember" => {
            let note = s("note");
            if note.trim().is_empty() {
                return "error: empty note".into();
            }
            match h.append_ollama("note", note.trim(), ctx.mode.name()) {
                Ok(()) => "noted".into(),
                Err(e) => format!("error: {e}"),
            }
        }
        "run_fix" => {
            let (fix, arg) = (s("name"), s("arg"));
            let out = run_fix(fix.trim(), arg.trim());
            let _ = h.append_ollama(
                "action",
                &format!("run_fix {fix} {arg} -> {}", first_line(&out)),
                ctx.mode.name(),
            );
            out
        }
        other => format!("error: unknown tool {other}"),
    }
}

fn timer(h: &History, action: &str, minutes: Option<f64>, at: &str, message: &str, id: usize) -> String {
    let path = &h.reminders;
    match action {
        "set" => match reminders::parse_due(minutes, at, chrono::Local::now()) {
            Ok(due) => match reminders::add(path, due, message) {
                Ok(r) => format!(
                    "Set #{} for {}{}",
                    r.id,
                    reminders::describe_due(r.due),
                    if r.message.is_empty() { String::new() } else { format!(": {}", r.message) }
                ),
                Err(e) => format!("error: {e}"),
            },
            Err(e) => format!("error: {e}"),
        },
        "list" => {
            let l = reminders::list(path);
            if l.is_empty() {
                "No timers or reminders are set.".into()
            } else {
                l.iter()
                    .map(|r| {
                        format!(
                            "#{} {}{}",
                            r.id,
                            reminders::describe_due(r.due),
                            if r.message.is_empty() { " (timer)".to_string() } else { format!(": {}", r.message) }
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            }
        }
        "cancel" => match reminders::cancel(path, id as u32) {
            Ok(r) => format!("Cancelled #{} ({})", r.id, if r.message.is_empty() { "timer" } else { &r.message }),
            Err(e) => format!("error: {e}"),
        },
        other => format!("error: unknown timer action {other}; use set, list or cancel"),
    }
}

pub(crate) fn expand_path(path: &str) -> PathBuf {
    expand(path)
}

fn expand(path: &str) -> PathBuf {
    if path == "~" {
        home()
    } else if let Some(rest) = path.strip_prefix("~/") {
        home().join(rest)
    } else if path.starts_with('/') {
        PathBuf::from(path)
    } else {
        // Relative paths are relative to the home directory, like bash's cwd.
        home().join(path)
    }
}

fn read_file(path: &str) -> String {
    read_file_at(path, 0)
}

fn read_file_at(path: &str, offset: usize) -> String {
    match fs::read(expand(path)) {
        Ok(b) => {
            if offset >= b.len() && !b.is_empty() {
                return format!("error: offset {offset} is past the end ({} bytes)", b.len());
            }
            let end = (offset + MAX_READ).min(b.len());
            let mut s = String::from_utf8_lossy(&b[offset..end]).into_owned();
            if end < b.len() {
                s += &format!(
                    "\n[{} more bytes; read again with offset {end}]",
                    b.len() - end
                );
            }
            s
        }
        Err(e) => format!("error: {e}"),
    }
}

fn list_dir(path: &str) -> String {
    match fs::read_dir(expand(path)) {
        Ok(rd) => {
            let mut v: Vec<String> = rd
                .filter_map(|e| e.ok())
                .map(|e| {
                    let dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
                    format!(
                        "{}{}",
                        e.file_name().to_string_lossy(),
                        if dir { "/" } else { "" }
                    )
                })
                .collect();
            v.sort();
            let total = v.len();
            v.truncate(200);
            let mut out = v.join("\n");
            if total > 200 {
                out += &format!("\n[{} more entries]", total - 200);
            }
            if out.is_empty() { "(empty)".into() } else { out }
        }
        Err(e) => format!("error: {e}"),
    }
}

/// Writes go through the sandbox too, so new files land in the ledger
/// (and become deletable by the model) and protected files stay protected.
fn write_file(ctx: &Ctx, path: &str, content: &str) -> String {
    if path.is_empty() {
        return "error: empty path".into();
    }
    let p = expand(path);
    let p = p.to_string_lossy();
    let out = run_sandboxed(
        ctx,
        &[
            "sh",
            "-c",
            r#"mkdir -p -- "$(dirname -- "$1")" && cat > "$1""#,
            "sh",
            &p,
        ],
        Some(content.as_bytes()),
    );
    if out == NO_OUTPUT {
        format!("wrote {} bytes to {p}", content.len())
    } else {
        out
    }
}

fn edit_file(ctx: &Ctx, path: &str, old: &str, new: &str) -> String {
    let p = expand(path);
    let text = match fs::read_to_string(&p) {
        Ok(t) => t,
        Err(e) => return format!("error: {e}"),
    };
    match replace_once(&text, old, new) {
        Ok(t) => write_file(ctx, path, &t),
        Err(e) => e,
    }
}

fn replace_once(text: &str, old: &str, new: &str) -> Result<String, String> {
    if old.is_empty() {
        return Err("error: `old` is empty".into());
    }
    match text.matches(old).count() {
        0 => Err("error: `old` was not found; read the file and copy the text exactly".into()),
        1 => {
            // Deleting a whole line: take its newline with it.
            let line = format!("{old}\n");
            if new.is_empty() && text.matches(&line).count() == 1 {
                Ok(text.replacen(&line, "", 1))
            } else {
                Ok(text.replacen(old, new, 1))
            }
        }
        k => Err(format!(
            "error: `old` appears {k} times; include more surrounding text so it's unique"
        )),
    }
}

fn memory_note(h: &History, section: &str, note: &str, guest: bool) -> String {
    let note = note.trim().trim_start_matches("- ").trim();
    if note.is_empty() {
        return "error: empty note".into();
    }
    let section = section.trim().trim_start_matches('#').trim();
    let section = if section.is_empty() { "Notes" } else { section };
    let dated = section.eq_ignore_ascii_case("log") || guest;
    let today = chrono::Local::now().format("%Y-%m-%d").to_string();
    let line = if dated && !note.starts_with(&today[..4]) {
        format!("- {today}: {note}")
    } else {
        format!("- {note}")
    };

    let text = h.memory_text();
    let mut lines: Vec<String> = text.lines().map(String::from).collect();
    let header = lines.iter().position(|l| {
        l.starts_with("## ")
            && l.trim_start_matches('#')
                .trim()
                .eq_ignore_ascii_case(section)
    });
    match header {
        Some(i) => {
            let mut at = lines[i + 1..]
                .iter()
                .position(|l| l.starts_with("## ") || l.starts_with("# "))
                .map(|p| i + 1 + p)
                .unwrap_or(lines.len());
            // Insert right after the section's last non-blank line.
            while at > i + 1 && lines[at - 1].trim().is_empty() {
                at -= 1;
            }
            lines.insert(at, line);
        }
        None => {
            if lines.last().is_some_and(|l| !l.trim().is_empty()) {
                lines.push(String::new());
            }
            lines.push(format!("## {section}"));
            lines.push(line);
        }
    }
    let mut out = lines.join("\n");
    out.push('\n');
    match fs::write(&h.memory, &out) {
        Ok(()) => format!(
            "saved under {section}. Memory is now {:.1} KB.",
            out.len() as f32 / 1024.0
        ),
        Err(e) => format!("error: {e}"),
    }
}

fn memory_edit(h: &History, old: &str, new: &str) -> String {
    let text = h.memory_text();
    match replace_once(&text, old, new) {
        Ok(t) => match fs::write(&h.memory, &t) {
            Ok(()) => format!("memory updated ({:.1} KB)", t.len() as f32 / 1024.0),
            Err(e) => format!("error: {e}"),
        },
        Err(e) => e,
    }
}

const NO_OUTPUT: &str = "(no output, success)";

/// Run `argv` under the seccomp sandbox, in the home directory, with a
/// timeout that kills the whole process group.
fn run_sandboxed(ctx: &Ctx, argv: &[&str], stdin: Option<&[u8]>) -> String {
    if argv.iter().any(|a| a.contains('\0')) {
        return "error: arguments can't contain NUL bytes".into();
    }
    if argv.get(2).is_some_and(|c| c.trim().is_empty()) && argv[0] == "bash" {
        return "error: empty command".into();
    }
    let mut cmd = match ctx.policy.command(argv[0]) {
        Ok(c) => c,
        Err(e) => return format!("error: {e}"),
    };
    let child = cmd
        .args(&argv[1..])
        .current_dir(home())
        .process_group(0)
        .stdin(if stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) => return format!("error: could not start the sandbox: {e}"),
    };
    if let (Some(data), Some(mut pipe)) = (stdin, child.stdin.take()) {
        let data = data.to_vec();
        thread::spawn(move || {
            let _ = pipe.write_all(&data);
        });
    }
    // Drain both pipes on threads so a chatty command can't deadlock on a full pipe.
    let mut out = child.stdout.take().unwrap();
    let mut err = child.stderr.take().unwrap();
    let out_t = thread::spawn(move || {
        let mut b = Vec::new();
        let _ = out.read_to_end(&mut b);
        b
    });
    let err_t = thread::spawn(move || {
        let mut b = Vec::new();
        let _ = err.read_to_end(&mut b);
        b
    });
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) if start.elapsed() > ctx.cmd_timeout => {
                unsafe { libc::kill(-(child.id() as i32), libc::SIGKILL) };
                let _ = child.wait();
                let o = out_t.join().unwrap_or_default();
                return format!(
                    "error: timed out after {}s (killed). Output so far:\n{}",
                    ctx.cmd_timeout.as_secs(),
                    clip(String::from_utf8_lossy(&o).into_owned())
                );
            }
            Ok(None) => thread::sleep(Duration::from_millis(50)),
            Err(e) => return format!("error: {e}"),
        }
    };
    let stdout = out_t.join().unwrap_or_default();
    let stderr = err_t.join().unwrap_or_default();
    let stderr = String::from_utf8_lossy(&stderr);
    for line in stderr.lines().filter(|l| l.starts_with("[sandbox]")) {
        eprintln!("{line}");
    }
    format_output(&String::from_utf8_lossy(&stdout), &stderr, status)
}

fn format_output(stdout: &str, stderr: &str, status: ExitStatus) -> String {
    let mut s = stdout.to_string();
    if !stderr.trim().is_empty() {
        s += "\n[stderr] ";
        s += stderr.trim();
    }
    if !status.success() {
        s += &format!("\n[exit status: {status}]");
    }
    if s.trim().is_empty() {
        NO_OUTPUT.into()
    } else {
        clip(s)
    }
}

fn clip(mut s: String) -> String {
    if s.len() > MAX_CMD_OUT {
        // Keep the start and the end: errors usually come last.
        let mut head = MAX_CMD_OUT * 2 / 3;
        while !s.is_char_boundary(head) {
            head -= 1;
        }
        let mut tail = s.len() - MAX_CMD_OUT / 3;
        while !s.is_char_boundary(tail) {
            tail += 1;
        }
        s = format!("{}\n[... truncated ...]\n{}", &s[..head], &s[tail..]);
    }
    s
}

fn diagnose(name: &str, arg: &str) -> String {
    let argv: Vec<&str> = match name {
        "ip_addr" => vec!["ip", "-brief", "addr"],
        "ip_route" => vec!["ip", "route"],
        "ip_link" => vec!["ip", "-brief", "link"],
        "nm_general" => vec!["nmcli", "general", "status"],
        "nm_devices" => vec!["nmcli", "device", "status"],
        "nm_connections" => vec!["nmcli", "connection", "show"],
        "wifi_list" => vec!["nmcli", "device", "wifi", "list"],
        "rfkill" => vec!["rfkill", "list"],
        "dns_status" => vec!["resolvectl", "status"],
        "resolv_conf" => return read_file("/etc/resolv.conf"),
        "nm_log" => vec![
            "journalctl",
            "-u",
            "NetworkManager",
            "-n",
            "40",
            "--no-pager",
        ],
        "ping" => {
            if !SAFE_ARG.is_match(arg) || arg.contains(' ') {
                return "error: ping needs a hostname or IP address".into();
            }
            vec!["ping", "-c", "3", "-W", "2", arg]
        }
        _ => return format!("error: unknown diagnostic {name}"),
    };
    run(&argv, Duration::from_secs(15))
}

fn run_fix(name: &str, arg: &str) -> String {
    let need_arg = || -> Result<(), String> {
        if SAFE_ARG.is_match(arg) {
            Ok(())
        } else {
            Err(format!(
                "error: {name} needs a valid interface/profile name"
            ))
        }
    };
    let t = Duration::from_secs(30);
    match name {
        "wifi_on" => run(&["nmcli", "radio", "wifi", "on"], t),
        "rfkill_unblock_wifi" => run(&["rfkill", "unblock", "wifi"], t),
        "networking_on" => run(&["nmcli", "networking", "on"], t),
        "restart_networking" => {
            let a = run(&["nmcli", "networking", "off"], t);
            std::thread::sleep(Duration::from_secs(2));
            let b = run(&["nmcli", "networking", "on"], t);
            std::thread::sleep(Duration::from_secs(5));
            format!("{a}\n{b}")
        }
        "wifi_rescan" => run(&["nmcli", "device", "wifi", "rescan"], t),
        "device_connect" => match need_arg() {
            Ok(()) => run(&["nmcli", "device", "connect", arg], t),
            Err(e) => e,
        },
        "connection_up" => match need_arg() {
            Ok(()) => run(&["nmcli", "connection", "up", "id", arg], t),
            Err(e) => e,
        },
        "device_reconnect" => match need_arg() {
            Ok(()) => {
                let a = run(&["nmcli", "device", "disconnect", arg], t);
                std::thread::sleep(Duration::from_secs(2));
                let b = run(&["nmcli", "device", "connect", arg], t);
                format!("{a}\n{b}")
            }
            Err(e) => e,
        },
        _ => format!("error: {name} is not an allowlisted fix"),
    }
}

pub(crate) fn run(argv: &[&str], timeout: Duration) -> String {
    let child = Command::new(argv[0])
        .args(&argv[1..])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) => return format!("error: could not run {}: {e}", argv[0]),
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if start.elapsed() > timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return format!("error: {} timed out", argv.join(" "));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(100)),
            Err(e) => return format!("error: {e}"),
        }
    }
    match child.wait_with_output() {
        Ok(o) => format_output(
            &String::from_utf8_lossy(&o.stdout),
            &String::from_utf8_lossy(&o.stderr),
            o.status,
        ),
        Err(e) => format!("error: {e}"),
    }
}

fn first_line(s: &str) -> &str {
    s.lines().next().unwrap_or("")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replace() {
        assert_eq!(replace_once("a\nb\nc\n", "b", "").unwrap(), "a\nc\n");
        assert_eq!(replace_once("a b", "b", "x").unwrap(), "a x");
        assert!(replace_once("b b", "b", "x").is_err());
        assert!(replace_once("a", "b", "x").is_err());
    }
}
