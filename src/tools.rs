//! Ollama's tools. Ollama never gets a shell. Every command it can trigger is
//! a fixed argv built here, run without a shell, and any arguments must match
//! a strict pattern.

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use regex::Regex;
use serde_json::{Value, json};

use crate::config::home;
use crate::history::History;
use crate::net;

const MAX_READ: usize = 32 * 1024;
const MAX_CMD_OUT: usize = 8 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// The user's connection is down. Diagnostics and allowlisted fixes.
    NetworkRepair,
    /// Claude is down but the internet works. Strictly read-only.
    ReadOnly,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::NetworkRepair => "network-repair",
            Mode::ReadOnly => "claude-down",
        }
    }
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

pub fn schemas(mode: Mode) -> Value {
    let diag_names: Vec<&str> = DIAGNOSTICS.iter().map(|d| d.0).collect();
    let diag_desc: String = DIAGNOSTICS
        .iter()
        .map(|(n, d)| format!("{n}: {d}"))
        .collect::<Vec<_>>()
        .join("; ");
    let mut tools = vec![
        tool(
            "read_file",
            "Read a text file (first 32 KB). Read-only. `~` means the home directory.",
            json!({"path": {"type": "string"}}),
            &["path"],
        ),
        tool(
            "list_dir",
            "List a directory. Read-only.",
            json!({"path": {"type": "string"}}),
            &["path"],
        ),
        tool(
            "diagnose",
            &format!("Run a read-only network diagnostic. Options: {diag_desc}"),
            json!({
                "name": {"type": "string", "enum": diag_names},
                "arg": {"type": "string", "description": "Only for ping"}
            }),
            &["name"],
        ),
        tool(
            "check_connectivity",
            "Test whether the internet and Claude's servers are reachable right now.",
            json!({}),
            &[],
        ),
        tool(
            "remember",
            "Append a short note to your own context file (ollama.jsonl) for future reference.",
            json!({"note": {"type": "string"}}),
            &["note"],
        ),
    ];
    if mode == Mode::NetworkRepair {
        let fix_names: Vec<&str> = FIXES.iter().map(|f| f.0).collect();
        let fix_desc: String = FIXES
            .iter()
            .map(|(n, d)| format!("{n}: {d}"))
            .collect::<Vec<_>>()
            .join("; ");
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
/// for the model to read.
pub fn call(mode: Mode, history: &History, name: &str, args: &Value) -> String {
    let s = |k: &str| {
        args.get(k)
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string()
    };
    match name {
        "read_file" => read_file(&s("path")),
        "list_dir" => list_dir(&s("path")),
        "diagnose" => diagnose(&s("name"), &s("arg")),
        "check_connectivity" => net::describe(),
        "remember" => {
            let note = s("note");
            if note.is_empty() {
                return "error: empty note".into();
            }
            match history.append_ollama("note", &note, mode.name()) {
                Ok(()) => "noted".into(),
                Err(e) => format!("error: {e}"),
            }
        }
        "run_fix" if mode == Mode::NetworkRepair => {
            let out = run_fix(&s("name"), &s("arg"));
            let _ = history.append_ollama(
                "action",
                &format!("run_fix {} {} -> {}", s("name"), s("arg"), first_line(&out)),
                mode.name(),
            );
            out
        }
        "run_fix" => "error: fixes are not allowed in this mode (read-only)".into(),
        other => format!("error: unknown tool {other}"),
    }
}

fn expand(path: &str) -> PathBuf {
    if path == "~" {
        home()
    } else if let Some(rest) = path.strip_prefix("~/") {
        home().join(rest)
    } else {
        PathBuf::from(path)
    }
}

fn read_file(path: &str) -> String {
    match fs::read(expand(path)) {
        Ok(b) => {
            let truncated = b.len() > MAX_READ;
            let mut s = String::from_utf8_lossy(&b[..b.len().min(MAX_READ)]).into_owned();
            if truncated {
                s += "\n[truncated]";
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
            v.truncate(300);
            v.join("\n")
        }
        Err(e) => format!("error: {e}"),
    }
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

fn run(argv: &[&str], timeout: Duration) -> String {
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
    let out = match child.wait_with_output() {
        Ok(o) => o,
        Err(e) => return format!("error: {e}"),
    };
    let mut s = String::from_utf8_lossy(&out.stdout).into_owned();
    let err = String::from_utf8_lossy(&out.stderr);
    if !err.trim().is_empty() {
        s += "\n[stderr] ";
        s += err.trim();
    }
    if !out.status.success() {
        s += &format!("\n[exit status: {}]", out.status);
    }
    if s.len() > MAX_CMD_OUT {
        let mut cut = MAX_CMD_OUT;
        while !s.is_char_boundary(cut) {
            cut -= 1;
        }
        s.truncate(cut);
        s += "\n[truncated]";
    }
    if s.trim().is_empty() {
        "(no output, success)".into()
    } else {
        s
    }
}

fn first_line(s: &str) -> &str {
    s.lines().next().unwrap_or("")
}
