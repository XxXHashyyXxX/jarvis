//! Kernel-enforced deletion policy for Claude.
//!
//! Claude may only delete (or move away) files and directories it created
//! itself. Everything else gets `EPERM`, and Claude is told to ask Hashyy.
//!
//! How: `claude -p` is started through a helper (this binary, invoked with
//! [`HELPER_ARG`]). The helper forks; the child installs a seccomp filter
//! that routes every create/delete/rename syscall to the helper through a
//! seccomp user-notification fd, then execs `claude`. The filter is
//! inherited by everything Claude starts (bash, rm, python, node, ...), so
//! there's no command to sneak around it.
//!
//! The helper keeps the ledger of created paths. It records successful
//! creates, and performs permitted deletes and renames itself (so they act
//! exactly on the path that was checked). Claude can read the ledger but not
//! write it.

use std::collections::BTreeSet;
use std::ffi::{CString, OsString, c_char};
use std::fs::{self, File};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use libc::{
    AT_FDCWD, AT_REMOVEDIR, EACCES, EBADF, EFAULT, ENAMETOOLONG, ENOENT, ENOSYS, EPERM, O_CREAT,
    O_RDWR, O_TRUNC, O_WRONLY,
};
use libseccomp::{
    ScmpAction, ScmpArgCompare, ScmpCompareOp, ScmpFd, ScmpFilterContext, ScmpNotifReq,
    ScmpNotifResp, ScmpNotifRespFlags, ScmpSyscall, notify_id_valid,
};
use serde::{Deserialize, Serialize};

pub const HELPER_ARG: &str = "__jarvis_sandbox";

const RENAME_EXCHANGE: u64 = 2;

/// Paths of Claude Code's own state. It manages these itself (sessions,
/// caches, lock files), so deletions there are always allowed.
const EXEMPT_IN_HOME: &[&str] = &[
    ".claude",
    ".cache/claude",
    ".local/share/claude",
    ".local/state/claude",
];

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Policy {
    pub ledger: PathBuf,
    /// Files Claude may read but never write (ollama.jsonl, the ledger).
    pub protected: Vec<PathBuf>,
    pub home: PathBuf,
}

impl Policy {
    /// A `Command` that runs `program` under the sandbox.
    pub fn command(&self, program: &str) -> Result<Command> {
        // /proc/self/exe still works after `cargo build` has replaced the binary.
        let mut c = Command::new("/proc/self/exe");
        c.arg(HELPER_ARG)
            .arg(serde_json::to_string(self)?)
            .arg(program);
        Ok(c)
    }

    fn exempt(&self, p: &Path) -> bool {
        let h = &self.home;
        EXEMPT_IN_HOME.iter().any(|d| p.starts_with(h.join(d)))
            // ~/.claude.json and its backups/temp files
            || (p.parent() == Some(h.as_path())
                && p.file_name().is_some_and(|n| n.as_bytes().starts_with(b".claude.json")))
            // /tmp/claude-* scratch space
            || p.strip_prefix("/tmp")
                .ok()
                .and_then(|r| r.components().next())
                .is_some_and(|c| c.as_os_str().as_bytes().starts_with(b"claude"))
    }

    fn protected(&self, p: &Path) -> bool {
        self.protected.iter().any(|x| x == p)
    }
}

// ---------------------------------------------------------------- ledger

struct Ledger {
    path: PathBuf,
    set: BTreeSet<PathBuf>,
    dirty: bool,
}

impl Ledger {
    fn load(path: &Path) -> Ledger {
        let set = fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .map(str::trim)
            .filter(|l| l.starts_with('/'))
            .map(PathBuf::from)
            .collect();
        Ledger {
            path: path.to_path_buf(),
            set,
            dirty: true,
        }
    }

    /// Forget paths that no longer exist, so a later file at the same path
    /// (made by someone else) isn't treated as Claude's.
    fn prune(&mut self) {
        let before = self.set.len();
        self.set.retain(|p| p.symlink_metadata().is_ok());
        self.dirty |= self.set.len() != before;
    }

    fn save(&mut self) {
        if !self.dirty {
            return;
        }
        let mut s = String::from(
            "# Files and directories Claude created through Jarvis. Claude may delete only these.\n\
             # Maintained by Jarvis; read-only for Claude. You can add or remove lines yourself.\n",
        );
        for p in &self.set {
            s += &p.to_string_lossy();
            s.push('\n');
        }
        let tmp = self.path.with_extension("tmp");
        if fs::write(&tmp, s).is_ok() && fs::rename(&tmp, &self.path).is_ok() {
            self.dirty = false;
        }
    }

    fn contains(&self, p: &Path) -> bool {
        self.set.contains(p)
    }

    fn add(&mut self, p: PathBuf) {
        self.dirty |= self.set.insert(p);
    }

    fn remove(&mut self, p: &Path) {
        self.dirty |= self.set.remove(p);
    }

    /// After renaming `src` to `dst`: move `src` and everything under it.
    fn rename(&mut self, src: &Path, dst: &Path) -> usize {
        let moved: Vec<PathBuf> = self
            .set
            .iter()
            .filter(|e| e.starts_with(src))
            .cloned()
            .collect();
        for e in &moved {
            self.set.remove(e);
            let rest = e.strip_prefix(src).unwrap();
            self.set.insert(if rest.as_os_str().is_empty() {
                dst.to_path_buf()
            } else {
                dst.join(rest)
            });
        }
        self.dirty |= !moved.is_empty();
        moved.len()
    }
}

// ---------------------------------------------------------------- helper process

/// Entry point when the binary is run as `jarvis __jarvis_sandbox <policy> <program> [args...]`.
pub fn helper_main(args: &[String]) -> ! {
    // If Jarvis dies, take the helper (and through it, Claude) down too.
    unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) };
    let code = helper(args).unwrap_or_else(|e| {
        eprintln!("[sandbox] {e:#}");
        125
    });
    std::process::exit(code)
}

fn helper(args: &[String]) -> Result<i32> {
    let (policy_json, cmd) = args.split_first().context("missing policy")?;
    if cmd.is_empty() {
        bail!("missing program");
    }
    let mut policy: Policy = serde_json::from_str(policy_json)?;
    policy.home = fs::canonicalize(&policy.home).unwrap_or(policy.home);
    policy.protected = policy
        .protected
        .iter()
        .map(|p| canonical_parent(p).unwrap_or_else(|_| p.clone()))
        .collect();
    let mut ledger = Ledger::load(&policy.ledger);
    ledger.prune();
    ledger.save();

    let argv: Vec<CString> = cmd
        .iter()
        .map(|a| CString::new(a.as_str()))
        .collect::<Result<_, _>>()?;
    let mut argv_ptrs: Vec<*const c_char> = argv.iter().map(|c| c.as_ptr()).collect();
    argv_ptrs.push(std::ptr::null());
    let filter = build_filter()?;

    // to_parent: child -> parent (notify fd number); to_child: parent -> child (go ahead).
    let mut to_parent = [0i32; 2];
    let mut to_child = [0i32; 2];
    unsafe {
        if libc::pipe2(to_parent.as_mut_ptr(), libc::O_CLOEXEC) != 0
            || libc::pipe2(to_child.as_mut_ptr(), libc::O_CLOEXEC) != 0
        {
            bail!("pipe2 failed");
        }
    }

    // SAFETY: this helper process is single-threaded, so fork is safe here.
    let child = unsafe { libc::fork() };
    if child < 0 {
        bail!("fork failed");
    }
    if child == 0 {
        unsafe {
            // Die with the helper: an unsupervised Claude must not keep running.
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
            if filter.load().is_err() {
                libc::_exit(126);
            }
            let Ok(fd) = filter.get_notify_fd() else {
                libc::_exit(126)
            };
            let b = fd.to_ne_bytes();
            libc::write(to_parent[1], b.as_ptr().cast(), 4);
            let mut ack = [0u8; 1];
            libc::read(to_child[0], ack.as_mut_ptr().cast(), 1);
            libc::execvp(argv_ptrs[0], argv_ptrs.as_ptr());
            let msg = b"[sandbox] exec failed\n";
            libc::write(2, msg.as_ptr().cast(), msg.len());
            libc::_exit(127);
        }
    }

    unsafe {
        libc::close(to_parent[1]);
        libc::close(to_child[0]);
    }
    let mut b = [0u8; 4];
    let n = unsafe { libc::read(to_parent[0], b.as_mut_ptr().cast(), 4) };
    if n != 4 {
        let code = wait_blocking(child);
        bail!(
            "could not install the seccomp filter (child exit {code}); refusing to run Claude unsandboxed"
        );
    }
    let child_fd = i32::from_ne_bytes(b);
    let notify_fd = unsafe {
        let pidfd = libc::syscall(libc::SYS_pidfd_open, child, 0) as i32;
        let fd = libc::syscall(libc::SYS_pidfd_getfd, pidfd, child_fd, 0) as i32;
        libc::close(pidfd);
        fd
    };
    if notify_fd < 0 {
        unsafe { libc::kill(child, libc::SIGKILL) };
        wait_blocking(child);
        bail!("could not take over the seccomp notify fd");
    }
    unsafe {
        libc::write(to_child[1], [1u8].as_ptr().cast(), 1);
        libc::close(to_child[1]);
        libc::close(to_parent[0]);
    }

    let code = supervise(notify_fd, child, &policy, &mut ledger);
    ledger.prune();
    ledger.save();
    Ok(code)
}

fn build_filter() -> Result<ScmpFilterContext> {
    let mut f = ScmpFilterContext::new(ScmpAction::Allow)?;
    // 32-bit syscalls (int 0x80) would bypass the x86_64 rules; refuse them.
    f.set_act_badarch(ScmpAction::Errno(ENOSYS))?;
    let sys = |n: &str| ScmpSyscall::from_name(n).with_context(|| format!("unknown syscall {n}"));

    for n in [
        "unlink",
        "unlinkat",
        "rmdir",
        "rename",
        "renameat",
        "renameat2",
        "creat",
        "mkdir",
        "mkdirat",
        "symlink",
        "symlinkat",
        "link",
        "linkat",
        "truncate",
    ] {
        f.add_rule(ScmpAction::Notify, sys(n)?)?;
    }
    // Opens matter only when they create or write.
    for (n, flags_arg) in [("open", 1u32), ("openat", 2u32)] {
        for m in [O_CREAT, O_WRONLY, O_RDWR, O_TRUNC] {
            let cmp =
                ScmpArgCompare::new(flags_arg, ScmpCompareOp::MaskedEqual(m as u64), m as u64);
            f.add_rule_conditional(ScmpAction::Notify, sys(n)?, &[cmp])?;
        }
    }
    // openat2 hides its flags in a struct and io_uring can unlink/rename
    // without syscalls. Both have fallbacks in libc/libuv, so just say ENOSYS.
    for n in ["openat2", "io_uring_setup"] {
        f.add_rule(ScmpAction::Errno(ENOSYS), sys(n)?)?;
    }
    Ok(f)
}

fn wait_blocking(pid: i32) -> i32 {
    let mut st = 0;
    unsafe { libc::waitpid(pid, &mut st, 0) };
    exit_code(st)
}

fn exit_code(st: i32) -> i32 {
    if libc::WIFEXITED(st) {
        libc::WEXITSTATUS(st)
    } else if libc::WIFSIGNALED(st) {
        128 + libc::WTERMSIG(st)
    } else {
        1
    }
}

fn supervise(fd: ScmpFd, child: i32, policy: &Policy, ledger: &mut Ledger) -> i32 {
    loop {
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let n = unsafe { libc::poll(&mut pfd, 1, 200) };
        if n > 0 && pfd.revents & libc::POLLIN != 0 {
            if let Ok(req) = ScmpNotifReq::receive(fd) {
                handle(fd, &req, policy, ledger);
            }
            continue;
        }
        if n == 0 {
            ledger.save();
        }
        let mut st = 0;
        let r = unsafe { libc::waitpid(child, &mut st, libc::WNOHANG) };
        if r == child {
            return exit_code(st);
        }
        if n > 0 && pfd.revents & libc::POLLHUP != 0 {
            // Nothing sandboxed is left; just wait for the child.
            return wait_blocking(child);
        }
    }
}

// ---------------------------------------------------------------- decisions

/// Decision to run once the request is known to still be valid.
type Plan<'a> = Box<dyn FnOnce(&mut Ledger, &mut Option<PathBuf>) -> Verdict + 'a>;

enum Verdict {
    /// Let the kernel run the syscall as-is.
    Continue,
    /// We performed the operation ourselves; this is its result.
    Done(Result<(), i32>),
    Deny(i32),
}

fn handle(fd: ScmpFd, req: &ScmpNotifReq, policy: &Policy, ledger: &mut Ledger) {
    let name = req.data.syscall.get_name().unwrap_or_default();
    let a = req.data.args;
    let pid = req.pid;
    let cwd = AT_FDCWD as u32 as u64;
    let path = |dirfd: u64, addr: u64| resolve(pid, dirfd, addr);

    // Gather everything from the target's memory first, then check that the
    // request is still alive (guards against PID reuse) before acting.
    let mut record: Option<PathBuf> = None;
    let plan: Plan<'_> = match name.as_str() {
        "unlink" => {
            let p = path(cwd, a[0]);
            Box::new(move |l, _| delete(policy, l, p, false))
        }
        "rmdir" => {
            let p = path(cwd, a[0]);
            Box::new(move |l, _| delete(policy, l, p, true))
        }
        "unlinkat" => {
            let p = path(a[0], a[1]);
            let dir = a[2] & AT_REMOVEDIR as u64 != 0;
            Box::new(move |l, _| delete(policy, l, p, dir))
        }
        "rename" => {
            let (s, d) = (path(cwd, a[0]), path(cwd, a[1]));
            Box::new(move |l, _| rename(policy, l, s, d, 0))
        }
        "renameat" => {
            let (s, d) = (path(a[0], a[1]), path(a[2], a[3]));
            Box::new(move |l, _| rename(policy, l, s, d, 0))
        }
        "renameat2" => {
            let (s, d) = (path(a[0], a[1]), path(a[2], a[3]));
            let flags = a[4];
            Box::new(move |l, _| rename(policy, l, s, d, flags))
        }
        "open" => {
            let p = path(cwd, a[0]);
            let fl = a[1];
            Box::new(move |_, r| open(policy, p, fl, r))
        }
        "openat" => {
            let p = path(a[0], a[1]);
            let fl = a[2];
            Box::new(move |_, r| open(policy, p, fl, r))
        }
        "creat" => {
            let p = path(cwd, a[0]);
            Box::new(move |_, r| open(policy, p, (O_CREAT | O_WRONLY | O_TRUNC) as u64, r))
        }
        "mkdir" => {
            let p = path(cwd, a[0]);
            Box::new(move |_, r| create(policy, p, r))
        }
        "mkdirat" => {
            let p = path(a[0], a[1]);
            Box::new(move |_, r| create(policy, p, r))
        }
        "symlink" | "link" => {
            let p = path(cwd, a[1]);
            Box::new(move |_, r| create(policy, p, r))
        }
        "symlinkat" => {
            let p = path(a[1], a[2]);
            Box::new(move |_, r| create(policy, p, r))
        }
        "linkat" => {
            let p = path(a[2], a[3]);
            Box::new(move |_, r| create(policy, p, r))
        }
        "truncate" => {
            let p = path(cwd, a[0]);
            Box::new(move |_, _| match p {
                Ok(p) if policy.protected(&p) => Verdict::Deny(EACCES),
                _ => Verdict::Continue,
            })
        }
        _ => Box::new(|_, _| Verdict::Continue),
    };

    if notify_id_valid(fd, req.id).is_err() {
        return;
    }
    let verdict = plan(ledger, &mut record);
    let empty = ScmpNotifRespFlags::empty();
    let resp = match verdict {
        Verdict::Continue => ScmpNotifResp::new_continue(req.id, empty),
        Verdict::Done(Ok(())) => ScmpNotifResp::new_val(req.id, 0, empty),
        Verdict::Done(Err(e)) | Verdict::Deny(e) => ScmpNotifResp::new_error(req.id, -e, empty),
    };
    let _ = resp.respond(fd);
    if let Some(p) = record {
        ledger.add(p);
    }
}

fn delete(policy: &Policy, ledger: &mut Ledger, p: Result<PathBuf, i32>, dir: bool) -> Verdict {
    let p = match p {
        Ok(p) => p,
        Err(e) => return Verdict::Deny(e),
    };
    if !ledger.contains(&p) && !policy.exempt(&p) {
        if p.symlink_metadata().is_ok() {
            eprintln!("[sandbox] blocked delete: {}", p.display());
            return Verdict::Deny(EPERM);
        }
        return Verdict::Deny(ENOENT);
    }
    let r = if dir {
        fs::remove_dir(&p)
    } else {
        fs::remove_file(&p)
    };
    if r.is_ok() {
        ledger.remove(&p);
    }
    Verdict::Done(r.map_err(|e| e.raw_os_error().unwrap_or(EPERM)))
}

fn rename(
    policy: &Policy,
    ledger: &mut Ledger,
    src: Result<PathBuf, i32>,
    dst: Result<PathBuf, i32>,
    flags: u64,
) -> Verdict {
    let (src, dst) = match (src, dst) {
        (Ok(s), Ok(d)) => (s, d),
        (Err(e), _) | (_, Err(e)) => return Verdict::Deny(e),
    };
    let owned = |p: &Path| ledger.contains(p) || policy.exempt(p);
    // Moving a file away is as good as deleting it from where it was.
    if !owned(&src) {
        if src.symlink_metadata().is_ok() {
            eprintln!(
                "[sandbox] blocked move: {} -> {}",
                src.display(),
                dst.display()
            );
            return Verdict::Deny(EPERM);
        }
        return Verdict::Deny(ENOENT);
    }
    if policy.protected(&dst) {
        return Verdict::Deny(EACCES);
    }
    // An exchange moves the destination too, so it must be Claude's as well.
    if flags & RENAME_EXCHANGE != 0 && !owned(&dst) {
        eprintln!(
            "[sandbox] blocked exchange: {} <-> {}",
            src.display(),
            dst.display()
        );
        return Verdict::Deny(EPERM);
    }
    let (Ok(cs), Ok(cd)) = (
        CString::new(src.as_os_str().as_bytes()),
        CString::new(dst.as_os_str().as_bytes()),
    ) else {
        return Verdict::Deny(ENOENT);
    };
    // Atomic saves (write a temp file, rename it over the original) must not
    // make the replaced file Claude's: it keeps its original owner.
    let replaces_foreign = dst.symlink_metadata().is_ok() && !owned(&dst);
    let r = unsafe { libc::renameat2(AT_FDCWD, cs.as_ptr(), AT_FDCWD, cd.as_ptr(), flags as u32) };
    if r != 0 {
        return Verdict::Done(Err(std::io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(EPERM)));
    }
    if flags & RENAME_EXCHANGE != 0 {
        let tmp = PathBuf::from("\0jarvis-exchange");
        ledger.rename(&src, &tmp);
        ledger.rename(&dst, &src);
        ledger.rename(&tmp, &dst);
    } else if replaces_foreign {
        ledger.rename(&src, &dst);
        ledger.remove(&dst);
    } else if ledger.rename(&src, &dst) == 0 && !policy.exempt(&dst) {
        // Moved out of Claude Code's own state dirs into the open: it's Claude's now.
        ledger.add(dst);
    }
    Verdict::Done(Ok(()))
}

fn open(
    policy: &Policy,
    p: Result<PathBuf, i32>,
    flags: u64,
    record: &mut Option<PathBuf>,
) -> Verdict {
    let Ok(p) = p else { return Verdict::Continue };
    let writes = flags & (O_WRONLY | O_RDWR | O_CREAT | O_TRUNC) as u64 != 0;
    if writes && policy.protected(&p) {
        eprintln!("[sandbox] blocked write: {}", p.display());
        return Verdict::Deny(EACCES);
    }
    if flags & O_CREAT as u64 != 0 && p.symlink_metadata().is_err() && !policy.exempt(&p) {
        *record = Some(p);
    }
    Verdict::Continue
}

fn create(policy: &Policy, p: Result<PathBuf, i32>, record: &mut Option<PathBuf>) -> Verdict {
    if let Ok(p) = p {
        if policy.protected(&p) {
            return Verdict::Deny(EACCES);
        }
        if p.symlink_metadata().is_err() && !policy.exempt(&p) {
            *record = Some(p);
        }
    }
    Verdict::Continue
}

// ---------------------------------------------------------------- paths

/// Read a NUL-terminated string from the target process's memory.
fn read_cstr(pid: u32, addr: u64) -> Result<PathBuf, i32> {
    if addr == 0 {
        return Err(EFAULT);
    }
    let mem = File::open(format!("/proc/{pid}/mem")).map_err(|_| EPERM)?;
    let mut out = Vec::new();
    let mut off = addr;
    let mut buf = [0u8; 256];
    while out.len() <= libc::PATH_MAX as usize {
        // Never read across a page boundary in one go: the next page may be unmapped.
        let to_page = 4096 - (off % 4096) as usize;
        let n = buf.len().min(to_page);
        let got = mem.read_at(&mut buf[..n], off).map_err(|_| EFAULT)?;
        if got == 0 {
            return Err(EFAULT);
        }
        if let Some(i) = buf[..got].iter().position(|&b| b == 0) {
            out.extend_from_slice(&buf[..i]);
            return Ok(PathBuf::from(OsString::from_vec(out)));
        }
        out.extend_from_slice(&buf[..got]);
        off += got as u64;
    }
    Err(ENAMETOOLONG)
}

/// Turn a (dirfd, path) syscall argument pair into an absolute path with a
/// canonical parent directory. The last component is left alone, since
/// unlink/rename act on a symlink itself, not on its target.
fn resolve(pid: u32, dirfd: u64, addr: u64) -> Result<PathBuf, i32> {
    let rel = read_cstr(pid, addr)?;
    if rel.as_os_str().is_empty() {
        return Err(ENOENT);
    }
    let full = if rel.is_absolute() {
        rel
    } else {
        let base = if dirfd as i32 == AT_FDCWD {
            format!("/proc/{pid}/cwd")
        } else {
            format!("/proc/{pid}/fd/{}", dirfd as i32)
        };
        fs::read_link(base).map_err(|_| EBADF)?.join(rel)
    };
    canonical_parent(&full)
}

fn canonical_parent(p: &Path) -> Result<PathBuf, i32> {
    let err = |e: std::io::Error| e.raw_os_error().unwrap_or(ENOENT);
    match (p.parent(), p.file_name()) {
        (Some(parent), Some(name)) if !parent.as_os_str().is_empty() => {
            Ok(fs::canonicalize(parent).map_err(err)?.join(name))
        }
        _ => fs::canonicalize(p).map_err(err),
    }
}
