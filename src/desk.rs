//! Everyday "JARVIS" tools: system status, a calculator, media and volume.
//! Commands are fixed argv lists run without a shell.

use std::fs;
use std::path::Path;
use std::time::Duration;

use crate::tools::run;

const T: Duration = Duration::from_secs(10);

// ---------------------------------------------------------------- system

pub fn system(action: &str) -> String {
    match action {
        "" | "status" => status(),
        "processes" => {
            let cpu = run(&["ps", "-eo", "pid,comm,%cpu,%mem", "--sort=-%cpu"], T);
            let mem = run(&["ps", "-eo", "pid,comm,%mem,rss", "--sort=-%mem"], T);
            let head = |s: &str| s.lines().take(7).collect::<Vec<_>>().join("\n");
            format!("Top by CPU:\n{}\n\nTop by memory (rss in KB):\n{}", head(&cpu), head(&mem))
        }
        other => format!("error: unknown action {other}; use status or processes"),
    }
}

fn status() -> String {
    let mut out = Vec::new();
    out.push(battery());
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    if let Ok(l) = fs::read_to_string("/proc/loadavg") {
        let v: Vec<&str> = l.split_whitespace().take(3).collect();
        out.push(format!(
            "CPU load (1/5/15 min): {} on {cores} threads",
            v.join(" / ")
        ));
    }
    if let Some(t) = cpu_temp() {
        out.push(format!("CPU temperature: {t:.0}°C"));
    }
    out.push(memory());
    let home = crate::config::home();
    let df = run(
        &["df", "-h", "--output=target,size,used,avail,pcent", "/", &home.to_string_lossy()],
        T,
    );
    out.push(format!("Disks:\n{}", dedup_lines(&df)));
    let gpu = run(
        &[
            "nvidia-smi",
            "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw",
            "--format=csv,noheader",
        ],
        T,
    );
    if !gpu.starts_with("error") && !gpu.contains("[exit status") {
        out.push(format!(
            "GPU (name, temp °C, load, VRAM used, VRAM total, power): {}",
            gpu.trim()
        ));
    }
    if let Ok(u) = fs::read_to_string("/proc/uptime") {
        let secs = u.split_whitespace().next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0) as u64;
        out.push(format!("Uptime: {} h {} min", secs / 3600, secs / 60 % 60));
    }
    out.join("\n")
}

fn read(p: &Path) -> Option<String> {
    fs::read_to_string(p).ok().map(|s| s.trim().to_string())
}

fn battery() -> String {
    let Ok(rd) = fs::read_dir("/sys/class/power_supply") else {
        return "Battery: unknown".into();
    };
    let mut bats = Vec::new();
    let mut ac = None;
    for e in rd.flatten() {
        let p = e.path();
        match read(&p.join("type")).as_deref() {
            Some("Battery") => {
                let cap = read(&p.join("capacity")).unwrap_or("?".into());
                let st = read(&p.join("status")).unwrap_or("?".into());
                let mut s = format!("{cap}% ({st})");
                // Time left from energy/power (µWh / µW), when the driver reports them.
                let num = |f: &str| read(&p.join(f)).and_then(|v| v.parse::<f64>().ok());
                if let (Some(now), Some(full), Some(pw)) =
                    (num("energy_now"), num("energy_full"), num("power_now"))
                {
                    if pw > 1e5 {
                        let h = match st.as_str() {
                            "Discharging" => Some(now / pw),
                            "Charging" => Some((full - now) / pw),
                            _ => None,
                        };
                        if let Some(h) = h {
                            s += &format!(
                                ", about {}h {:02}min {}",
                                h as u64,
                                (h.fract() * 60.0) as u64,
                                if st == "Charging" { "to full" } else { "left" }
                            );
                        }
                    }
                }
                bats.push(s);
            }
            Some("Mains") => ac = read(&p.join("online")).map(|o| o == "1"),
            _ => {}
        }
    }
    let ac = match ac {
        Some(true) => ", charger connected",
        Some(false) => ", on battery",
        None => "",
    };
    if bats.is_empty() {
        format!("Battery: none found{ac}")
    } else {
        format!("Battery: {}{ac}", bats.join(", "))
    }
}

fn cpu_temp() -> Option<f64> {
    let mut best: Option<f64> = None;
    for e in fs::read_dir("/sys/class/thermal").ok()?.flatten() {
        let p = e.path();
        let kind = read(&p.join("type")).unwrap_or_default();
        let t = read(&p.join("temp")).and_then(|v| v.parse::<f64>().ok())? / 1000.0;
        if kind == "x86_pkg_temp" {
            return Some(t);
        }
        if t > 0.0 && best.is_none_or(|b| t > b) {
            best = Some(t);
        }
    }
    best
}

fn memory() -> String {
    let info = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let kb = |k: &str| {
        info.lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.0)
    };
    let gb = |v: f64| v / 1024.0 / 1024.0;
    let total = kb("MemTotal:");
    let avail = kb("MemAvailable:");
    let swap_t = kb("SwapTotal:");
    let swap_f = kb("SwapFree:");
    format!(
        "RAM: {:.1} of {:.1} GB used ({:.0}%); swap {:.1} of {:.1} GB used",
        gb(total - avail),
        gb(total),
        if total > 0.0 { (total - avail) / total * 100.0 } else { 0.0 },
        gb(swap_t - swap_f),
        gb(swap_t)
    )
}

/// `df` lists a mount twice when / and home are the same filesystem.
fn dedup_lines(s: &str) -> String {
    let mut seen = Vec::new();
    for l in s.lines() {
        if !seen.contains(&l) {
            seen.push(l);
        }
    }
    seen.join("\n")
}

// ---------------------------------------------------------------- calculator

const PY_CALC: &str = r#"
import ast, math, operator as o, sys
ops = {ast.Add: o.add, ast.Sub: o.sub, ast.Mult: o.mul, ast.Div: o.truediv, ast.FloorDiv: o.floordiv,
       ast.Mod: o.mod, ast.Pow: o.pow, ast.USub: o.neg, ast.UAdd: o.pos}
names = {k: getattr(math, k) for k in dir(math) if not k.startswith('_')}
names.update(abs=abs, round=round, min=min, max=max)
def ev(n):
    if isinstance(n, ast.Expression): return ev(n.body)
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in ops:
        if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 10000: raise ValueError("exponent too large")
        return ops[type(n.op)](ev(n.left), ev(n.right))
    if isinstance(n, ast.UnaryOp) and type(n.op) in ops: return ops[type(n.op)](ev(n.operand))
    if isinstance(n, ast.Name) and n.id in names: return names[n.id]
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in names:
        return names[n.func.id](*[ev(a) for a in n.args])
    raise ValueError("unsupported: " + ast.dump(n)[:60])
expr = sys.argv[1].replace('^', '**')
print(ev(ast.parse(expr, mode='eval')))
"#;

pub fn calculate(expr: &str) -> String {
    let expr = expr.trim();
    if expr.is_empty() {
        return "error: empty expression".into();
    }
    // qalc (libqalculate) does math, units, currencies and dates. The leading
    // space stops an expression like "-5+3" from being read as an option.
    let q = run(&["qalc", "-t", &format!(" {expr}")], T);
    if !q.starts_with("error: could not run") {
        if q.contains("[exit status") {
            return format!("error: {q}");
        }
        return format!("{expr} = {}", q.trim());
    }
    // Fallback: plain arithmetic in a restricted Python evaluator.
    let p = run(&["python3", "-I", "-c", PY_CALC, expr], T);
    if p.contains("[exit status") || p.starts_with("error") {
        let why = p
            .lines()
            .rev()
            .find(|l| l.contains("Error"))
            .map(|l| l.trim_start_matches("[stderr]").trim())
            .unwrap_or("not plain arithmetic");
        format!(
            "error: couldn't evaluate that ({why}). Only plain arithmetic works without qalc; for percentages, units and currencies Hashyy should install it: sudo pacman -S libqalculate"
        )
    } else {
        format!("{expr} = {}", p.trim())
    }
}

// ---------------------------------------------------------------- media

const SINK: &str = "@DEFAULT_AUDIO_SINK@";

pub fn media(action: &str, value: Option<f64>) -> String {
    let player = |cmd: &str| {
        let out = run(&["playerctl", cmd], T);
        if out.contains("No players found") {
            "No media player is running.".to_string()
        } else if out == "(no output, success)" {
            format!("done ({cmd}). {}", now_playing())
        } else {
            out
        }
    };
    let vol = |args: &[&str]| {
        let out = run(args, T);
        if out == "(no output, success)" {
            volume()
        } else {
            out
        }
    };
    match action {
        "play" | "pause" | "next" | "previous" | "stop" => player(action),
        "toggle" | "play_pause" => player("play-pause"),
        "now_playing" => now_playing(),
        "volume" | "get_volume" => volume(),
        "volume_up" | "volume_down" => {
            let step = value.unwrap_or(10.0).clamp(1.0, 50.0);
            let dir = if action == "volume_up" { "+" } else { "-" };
            vol(&["wpctl", "set-volume", "-l", "1.0", SINK, &format!("{step:.0}%{dir}")])
        }
        "set_volume" => match value {
            Some(v) => {
                let v = v.clamp(0.0, 100.0) / 100.0;
                vol(&["wpctl", "set-volume", "-l", "1.0", SINK, &format!("{v:.2}")])
            }
            None => "error: set_volume needs value (0-100)".into(),
        },
        "mute" => vol(&["wpctl", "set-mute", SINK, "1"]),
        "unmute" => vol(&["wpctl", "set-mute", SINK, "0"]),
        other => format!("error: unknown media action {other}"),
    }
}

fn now_playing() -> String {
    let out = run(
        &[
            "playerctl",
            "metadata",
            "--format",
            "{{status}}: {{artist}} - {{title}} (in {{playerName}})",
        ],
        T,
    );
    if out.contains("No players found") || out.contains("[exit status") {
        "Nothing is playing.".into()
    } else {
        out.trim().to_string()
    }
}

fn volume() -> String {
    let out = run(&["wpctl", "get-volume", SINK], T);
    // "Volume: 0.45 [MUTED]"
    match out
        .split_whitespace()
        .nth(1)
        .and_then(|v| v.parse::<f64>().ok())
    {
        Some(v) => format!(
            "Volume is {:.0}%{}",
            v * 100.0,
            if out.contains("MUTED") { " (muted)" } else { "" }
        ),
        None => out,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_calculator() {
        let r = run(&["python3", "-I", "-c", PY_CALC, "2^10 + sqrt(16) * 3"], T);
        assert_eq!(r.trim(), "1036.0");
        let bad = run(&["python3", "-I", "-c", PY_CALC, "__import__('os').system('id')"], T);
        assert!(bad.contains("exit status"), "{bad}");
    }
}

// ---------------------------------------------------------------- opening things

/// What `open` resolved a request to.
struct Target {
    /// argv that opens it.
    argv: Vec<String>,
    /// For the spoken confirmation.
    label: String,
    /// Window classes that the resulting window may have.
    classes: Vec<String>,
}

/// What the model asked to open.
pub enum Open<'a> {
    Website(&'a str),
    Path(&'a str),
    App(&'a str),
    /// Old-style single argument: guess which kind it is.
    Guess(&'a str),
}

/// Open a website, file, folder or app and bring its window to the front.
///
/// Apps are started outside the model's sandbox (a browser must not run
/// under the deletion filter), detached from Jarvis so restarting Jarvis
/// doesn't close them. GNOME on Wayland won't let a background program
/// raise a window, so the window is activated through the Window Calls
/// extension's D-Bus API.
pub fn open(what: Open) -> String {
    let target = match what {
        Open::Website(w) => resolve_url(w),
        Open::Path(p) => resolve_path(p),
        Open::App(a) => resolve_app(a),
        Open::Guess(g) => resolve(g),
    };
    let target = match target {
        Ok(t) => t,
        Err(e) => return format!("error: {e}"),
    };
    eprintln!("  open: {} -> {:?}", target.label, target.argv);
    let before = list_windows();
    if let Err(e) = launch(&target.argv) {
        return format!("error: couldn't open {}: {e}", target.label);
    }
    match before {
        Ok(before) => {
            let classes = target.classes.clone();
            // Titles of the app's existing windows: when a browser opens a tab,
            // the window it lands in changes its title to the page's.
            let titles: Vec<(u64, String)> = before
                .iter()
                .filter(|w| matches(w, &classes))
                .map(|w| (w.id, window_title(w.id)))
                .collect();
            std::thread::spawn(move || raise(&classes, &before, &titles));
            format!("Opened {}. It will come to the front.", target.label)
        }
        Err(e) => {
            eprintln!("can't raise windows: {e}");
            format!(
                "Opened {}, but couldn't bring it to the front: the Window Calls GNOME extension isn't available ({e}). \
                 Hashyy can install it from extensions.gnome.org/extension/4724/window-calls/.",
                target.label
            )
        }
    }
}

/// "youtube" -> https://youtube.com, "youtube.com/feed" -> https://youtube.com/feed
fn normalize_url(w: &str) -> Result<String, String> {
    let w = w.trim().trim_end_matches(['.', ',']);
    if w.is_empty() {
        return Err("empty website".into());
    }
    if w.contains(' ') {
        return Err(format!("\"{w}\" isn't a web address; use web_search to find the site first"));
    }
    let lower = w.to_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return Ok(w.to_string());
    }
    let host = w.split('/').next().unwrap_or(w);
    if host.contains('.') {
        Ok(format!("https://{w}"))
    } else {
        // A bare site name ("youtube", "github"): the .com is by far the likeliest.
        Ok(format!("https://{host}.com{}", &w[host.len()..]))
    }
}

fn resolve_url(w: &str) -> Result<Target, String> {
    let url = normalize_url(w)?;
    let browser = run(&["xdg-settings", "get", "default-web-browser"], T);
    Ok(Target {
        argv: vec!["xdg-open".into(), url.clone()],
        label: url,
        classes: desktop_classes(browser.trim()),
    })
}

fn resolve_path(p: &str) -> Result<Target, String> {
    let path = crate::tools::expand_path(p.trim());
    if !path.exists() {
        return Err(format!("{} doesn't exist", path.display()));
    }
    let p = path.to_string_lossy().to_string();
    let mime = if path.is_dir() {
        "inode/directory".to_string()
    } else {
        run(&["xdg-mime", "query", "filetype", &p], T).trim().to_string()
    };
    let app = run(&["xdg-mime", "query", "default", &mime], T);
    Ok(Target {
        argv: vec!["xdg-open".into(), p.clone()],
        label: p,
        classes: desktop_classes(app.trim()),
    })
}

fn resolve_app(a: &str) -> Result<Target, String> {
    let app = find_app(a.trim())
        .ok_or_else(|| format!("no installed app matches \"{}\"; if it's a website, pass it as website", a.trim()))?;
    Ok(Target {
        argv: vec!["gio".into(), "launch".into(), app.path.to_string_lossy().to_string()],
        label: app.name.clone(),
        classes: app.classes(),
    })
}

fn resolve(what: &str) -> Result<Target, String> {
    let what = what.trim();
    if what.is_empty() {
        return Err("nothing to open".into());
    }
    let lower = what.to_lowercase();
    let looks_like_url = lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("www.")
        || (!what.contains(' ')
            && !what.starts_with('/')
            && !what.starts_with('~')
            && what.contains('.')
            && what.split('/').next().unwrap_or("").rsplit('.').next().is_some_and(|tld| tld.len() >= 2 && tld.chars().all(|c| c.is_ascii_alphabetic())));
    if looks_like_url {
        return resolve_url(what);
    }
    if crate::tools::expand_path(what).exists() {
        return resolve_path(what);
    }
    resolve_app(what)
}

fn launch(argv: &[String]) -> Result<(), String> {
    use std::os::unix::process::CommandExt;
    use std::process::{Command, Stdio};
    // When Jarvis runs as a systemd service, start the program as its own
    // transient unit, so it isn't in Jarvis's cgroup and survives Jarvis
    // restarting. ExitType=cgroup: when xdg-open exits, wait for its helpers
    // (a browser's launcher handing the URL over) instead of killing them.
    let mut cmd = if running_as_service() {
        let mut c = Command::new("systemd-run");
        c.args(["--user", "--collect", "--quiet", "-p", "ExitType=cgroup"]);
        for var in [
            "WAYLAND_DISPLAY",
            "DISPLAY",
            "XDG_CURRENT_DESKTOP",
            "XDG_SESSION_TYPE",
            "DBUS_SESSION_BUS_ADDRESS",
            "XAUTHORITY",
        ] {
            if let Ok(v) = std::env::var(var) {
                c.arg(format!("--setenv={var}={v}"));
            }
        }
        c.arg("--").args(argv);
        c
    } else {
        let mut c = Command::new(&argv[0]);
        c.args(&argv[1..]);
        c
    };
    let shown = if running_as_service() { "systemd-run" } else { argv[0].as_str() };
    // Like `setsid`: a new session with no controlling terminal. A mere
    // background process group of Jarvis's terminal isn't enough: the
    // browser's launcher helper can get stopped or hung up there before it
    // hands the URL to the running browser.
    unsafe {
        cmd.pre_exec(|| {
            if libc::setsid() < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut child = cmd
        .current_dir(crate::config::home())
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| e.to_string())?;
    // xdg-open / gio launch / systemd-run return quickly; report their failures.
    let start = std::time::Instant::now();
    while start.elapsed() < Duration::from_secs(3) {
        match child.try_wait() {
            Ok(Some(st)) if st.success() => {
                eprintln!("  {shown} exited OK");
                return Ok(());
            }
            Ok(Some(st)) => return Err(format!("{shown} exited with {st}")),
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(e) => return Err(e.to_string()),
        }
    }
    // Still running (the app itself, when started directly): reap it later.
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

/// Is Jarvis itself a systemd service (e.g. jarvis.service)? Checked by
/// cgroup: INVOCATION_ID isn't reliable, because GNOME's terminals are
/// systemd services too and every shell inside them inherits it.
fn running_as_service() -> bool {
    fs::read_to_string("/proc/self/cgroup")
        .ok()
        .and_then(|c| {
            c.lines()
                .find_map(|l| l.strip_prefix("0::"))
                .map(|p| p.trim().ends_with(".service"))
        })
        .unwrap_or(false)
}

// ---- windows (GNOME Shell + Window Calls extension)

#[derive(Debug, Clone)]
struct Win {
    id: u64,
    class: String,
    instance: String,
    current_ws: bool,
}

const WC_DEST: [&str; 6] = [
    "--session",
    "--dest",
    "org.gnome.Shell",
    "--object-path",
    "/org/gnome/Shell/Extensions/Windows",
    "--method",
];

fn list_windows() -> Result<Vec<Win>, String> {
    let mut argv = vec!["gdbus", "call"];
    argv.extend(WC_DEST);
    argv.push("org.gnome.Shell.Extensions.Windows.List");
    let out = run(&argv, Duration::from_secs(3));
    parse_windows(&out).ok_or_else(|| first_line_of(&out))
}

/// gdbus prints `('[{...}, ...]',)`.
fn parse_windows(out: &str) -> Option<Vec<Win>> {
    let (a, b) = (out.find('[')?, out.rfind(']')?);
    let json = out[a..=b].replace("\\'", "'");
    let v: serde_json::Value = serde_json::from_str(&json).ok()?;
    Some(
        v.as_array()?
            .iter()
            .filter(|w| w["window_type"].as_i64().unwrap_or(0) == 0)
            .filter_map(|w| {
                Some(Win {
                    id: w["id"].as_u64()?,
                    class: w["wm_class"].as_str().unwrap_or("").to_lowercase(),
                    instance: w["wm_class_instance"].as_str().unwrap_or("").to_lowercase(),
                    current_ws: w["in_current_workspace"].as_bool().unwrap_or(true),
                })
            })
            .collect(),
    )
}

fn first_line_of(s: &str) -> String {
    s.lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("no reply")
        .trim_start_matches("[stderr]")
        .trim()
        .to_string()
}

fn matches(w: &Win, classes: &[String]) -> bool {
    classes.iter().any(|c| {
        let c = c.as_str();
        !c.is_empty()
            && [w.class.as_str(), w.instance.as_str()]
                .iter()
                .any(|x| !x.is_empty() && (*x == c || x.ends_with(&format!(".{c}")) || c.ends_with(&format!(".{x}"))))
    })
}

fn window_title(id: u64) -> String {
    let mut argv = vec!["gdbus", "call"];
    argv.extend(WC_DEST);
    argv.push("org.gnome.Shell.Extensions.Windows.GetTitle");
    let id = id.to_string();
    argv.push(&id);
    run(&argv, Duration::from_secs(3)).trim().to_string()
}

fn activate(w: &Win, why: &str) {
    let mut argv = vec!["gdbus", "call"];
    argv.extend(WC_DEST);
    argv.push("org.gnome.Shell.Extensions.Windows.Activate");
    let id = w.id.to_string();
    argv.push(&id);
    let out = run(&argv, Duration::from_secs(3));
    eprintln!("raised window {} ({}, {why}): {}", w.id, w.class, first_line_of(&out));
}

/// Wait for the right window and activate it:
/// 1. a new window of the app (it just started, or opened a new window);
/// 2. an existing window whose title changed (a browser opened a tab in it);
/// 3. after a few seconds, the app's most recent window on this workspace.
fn raise(classes: &[String], before: &[Win], titles: &[(u64, String)]) {
    let start = std::time::Instant::now();
    while start.elapsed() < Duration::from_secs(12) {
        std::thread::sleep(Duration::from_millis(250));
        let Ok(now) = list_windows() else { return };
        let new: Vec<&Win> = now
            .iter()
            .filter(|w| !before.iter().any(|b| b.id == w.id))
            .filter(|w| matches(w, classes) || classes.is_empty())
            .collect();
        if let Some(w) = new.last() {
            return activate(w, "new window");
        }
        let changed = now.iter().find(|w| {
            titles
                .iter()
                .any(|(id, t)| *id == w.id && window_title(w.id) != *t)
        });
        if let Some(w) = changed {
            return activate(w, "title changed");
        }
        if start.elapsed() > Duration::from_secs(4) {
            let existing: Vec<&Win> = now.iter().filter(|w| matches(w, classes)).collect();
            if let Some(w) = existing.iter().rev().find(|w| w.current_ws).or(existing.last()) {
                return activate(w, "most recent");
            }
        }
    }
    eprintln!("couldn't find a window to raise (classes {classes:?})");
}

// ---- .desktop files

struct App {
    id: String,
    path: std::path::PathBuf,
    name: String,
    wm_class: Option<String>,
}

impl App {
    fn classes(&self) -> Vec<String> {
        let mut v = desktop_classes(&self.id);
        if let Some(c) = &self.wm_class {
            v.insert(0, c.to_lowercase());
        }
        v.push(self.name.to_lowercase());
        v
    }
}

/// Likely window classes for a desktop id like "org.mozilla.firefox.desktop".
fn desktop_classes(id: &str) -> Vec<String> {
    let stem = id.trim().trim_end_matches(".desktop").to_lowercase();
    if stem.is_empty() {
        return Vec::new();
    }
    let mut v = vec![stem.clone()];
    if let Some(last) = stem.rsplit('.').next() {
        if last != stem {
            v.push(last.to_string());
        }
    }
    // The .desktop file may name the real class.
    if let Some(app) = app_dirs()
        .iter()
        .map(|d| d.join(format!("{}.desktop", id.trim().trim_end_matches(".desktop"))))
        .find(|p| p.is_file())
        .and_then(|p| parse_desktop(&p))
    {
        if let Some(c) = app.wm_class {
            v.insert(0, c.to_lowercase());
        }
    }
    v
}

fn app_dirs() -> Vec<std::path::PathBuf> {
    let home = crate::config::home();
    vec![
        home.join(".local/share/applications"),
        home.join(".local/share/flatpak/exports/share/applications"),
        "/var/lib/flatpak/exports/share/applications".into(),
        "/usr/local/share/applications".into(),
        "/usr/share/applications".into(),
    ]
}

fn parse_desktop(p: &Path) -> Option<App> {
    let text = fs::read_to_string(p).ok()?;
    let mut in_entry = false;
    let (mut name, mut wm_class, mut hidden) = (None, None, false);
    let mut extra = String::new();
    for l in text.lines() {
        let l = l.trim();
        if l.starts_with('[') {
            in_entry = l == "[Desktop Entry]";
            continue;
        }
        if !in_entry {
            continue;
        }
        if let Some(v) = l.strip_prefix("Name=") {
            name.get_or_insert(v.to_string());
        } else if let Some(v) = l.strip_prefix("StartupWMClass=") {
            wm_class = Some(v.to_string());
        } else if l == "NoDisplay=true" || l == "Hidden=true" {
            hidden = true;
        } else if let Some(v) = l.strip_prefix("GenericName=").or_else(|| l.strip_prefix("Keywords=")) {
            extra += v;
            extra.push(';');
        }
    }
    let id = p.file_stem()?.to_string_lossy().to_string();
    if hidden {
        return None;
    }
    Some(App {
        id,
        path: p.to_path_buf(),
        name: name.unwrap_or_default() + if extra.is_empty() { "" } else { "\u{1}" } + &extra,
        wm_class,
    })
}

fn find_app(query: &str) -> Option<App> {
    let q = query.trim().to_lowercase();
    let mut best: Option<(u32, App)> = None;
    for dir in app_dirs() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().is_none_or(|x| x != "desktop") {
                continue;
            }
            let Some(mut app) = parse_desktop(&p) else { continue };
            // Name and "GenericName;Keywords" were packed together above.
            let (name, extra) = match app.name.split_once('\u{1}') {
                Some((n, x)) => (n.to_string(), x.to_lowercase()),
                None => (app.name.clone(), String::new()),
            };
            app.name = name.clone();
            let stem = app.id.to_lowercase();
            let last = stem.rsplit('.').next().unwrap_or(&stem).to_string();
            let n = name.to_lowercase();
            let score = if stem == q || last == q {
                100
            } else if n == q {
                90
            } else if n.starts_with(&q) {
                70
            } else if stem.contains(&q) || n.contains(&q) {
                50
            } else if extra.split(';').any(|k| k.trim() == q) {
                40
            } else if extra.contains(&q) {
                30
            } else {
                0
            };
            if score > 0 && best.as_ref().is_none_or(|(s, _)| score > *s) {
                best = Some((score, app));
            }
        }
    }
    best.map(|(_, a)| a)
}

#[cfg(test)]
mod open_tests {
    use super::*;

    #[test]
    fn windows_and_matching() {
        let out = r#"('[{"wm_class":"firefox","wm_class_instance":"firefox","pid":1,"id":111,"window_type":0,"in_current_workspace":true},{"wm_class":"org.gnome.Nautilus","wm_class_instance":"org.gnome.Nautilus","pid":2,"id":222,"window_type":0,"in_current_workspace":false}]',)"#;
        let w = parse_windows(out).unwrap();
        assert_eq!(w.len(), 2);
        assert!(matches(&w[0], &desktop_classes("firefox.desktop")));
        assert!(matches(&w[0], &["org.mozilla.firefox".into()]));
        assert!(matches(&w[1], &desktop_classes("org.gnome.Nautilus.desktop")));
        assert!(!matches(&w[1], &desktop_classes("firefox.desktop")));
        assert!(parse_windows("Error: GDBus.Error:org.freedesktop.DBus.Error.UnknownMethod").is_none());
    }

    #[test]
    fn normalizing() {
        assert_eq!(normalize_url("youtube").unwrap(), "https://youtube.com");
        assert_eq!(normalize_url("youtube.com").unwrap(), "https://youtube.com");
        assert_eq!(normalize_url("github/trending").unwrap(), "https://github.com/trending");
        assert_eq!(normalize_url("https://www.youtube.com/").unwrap(), "https://www.youtube.com/");
        assert!(normalize_url("the youtube homepage").is_err());
    }

    #[test]
    fn urls() {
        for u in ["youtube.com", "https://youtube.com", "www.youtube.com"] {
            let t = resolve(u).unwrap();
            assert_eq!(t.argv[0], "xdg-open", "{u}");
            assert!(t.argv[1].starts_with("https://"), "{u}");
        }
    }
}
