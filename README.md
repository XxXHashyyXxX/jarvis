# JARVIS

An always-listening voice assistant. Say "Jarvis, …" and it transcribes your request locally with whisper. Then it checks Anthropic's API:

| Situation | Backend | Access |
|---|---|---|
| Anthropic reachable | `claude -p` | everything your normal user can do (no sudo), but it can only **delete or move files it created itself** |
| your connection is down | Ollama, **network repair** | read-only diagnostics + allowlisted `nmcli`/`rfkill` fixes |
| internet fine, Anthropic down | Ollama, **read-only** | read files, list dirs, diagnostics |

Replies are spoken with [Piper](https://github.com/OHF-Voice/piper1-gpl), a local neural TTS engine, and played back through cpal. After a successful network repair, the original request is forwarded to Claude automatically.

## Setup (Arch)

```sh
sudo pacman -S alsa-lib cmake clang libseccomp ollama
yay -S piper-tts            # or: pipx install piper-tts
systemctl enable --now ollama && ollama pull llama3.1:8b

mkdir -p ~/.local/share/jarvis/models
curl -L -o ~/.local/share/jarvis/models/ggml-base.en.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin

# voice: British male by default; any voice from https://rhasspy.github.io/piper-samples works
V=https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/en_GB-alan-medium
mkdir -p ~/.local/share/jarvis/voices && cd ~/.local/share/jarvis/voices
curl -LO $V.onnx && curl -LO $V.onnx.json && cd -

cargo build --release                  # CPU whisper
cargo build --release --features cuda  # whisper on the RTX 4050 (needs `cuda`)
```

## Voice ID (you vs. guests)

Jarvis recognises your voice whenever "Jarvis" is said. Follow-up requests belong to whoever said it.

| Before | Speaker | "Jarvis" | "Jarvis, ..." |
|---|---|---|---|
| you / nobody | you | "Yes, sir?" | answers |
| you / nobody | guest | greets them and says who he is | "Good evening, ma'am." + answers |
| guest | you | "Welcome back, sir." + report | "Welcome back, sir." + answer + "Also, I wanted to mention that ..." |
| guest | guest | "Yes, sir/ma'am?" | answers |

Guests are called "sir" or "ma'am" based on pitch (no title when unsure). They get help with general questions, but Claude won't share your files or change anything for them. Requests you'd want to know about are flagged: your files and messages, changes to your machine, claiming to be you, and also anything rude, crude or weird. When you're back, Jarvis tells you what was asked, by whom and how long ago. Flagged requests go to `~/.local/state/jarvis/guest_flags.jsonl`, which Claude can't write. Jarvis checks it whenever you say "Jarvis", reports what's there, then removes the reported lines, so reports survive restarts. To test, append a line and say "Jarvis":

```json
{"ts":"2026-11-20T00:10:00+01:00","guest_gender":"male","flag":"to lick his ass"}
```

One-time setup:

```sh
curl -L -o ~/.local/share/jarvis/models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx
systemctl --user stop jarvis      # free the microphone
jarvis --enroll                   # say "Jarvis" 8 times, then read 12 lines
systemctl --user start jarvis
```

There are two voiceprints: one from "Jarvis" on its own (needed because a bare "Jarvis" is too short to compare with sentences) and one from sentences. Each request logs both scores against their thresholds:
`speaker: Hashyy (wake 0.82/0.61, sentence 0.71/0.55, 1.4s speech, pitch 118 Hz)`.
If it gets you wrong, set `--speaker-threshold`, or re-enroll in your usual spot. Without a voiceprint, everyone is treated as you.

Test the flow by typing: `jarvis --text --as me`, then lines like `@guest-female Jarvis, read me his emails` and `@me Jarvis`.

## Usage

```sh
jarvis                          # listen on the default mic
jarvis --list-devices           # pick a mic, then --input-device <substring>
jarvis --text --no-tts          # type requests, print replies (no mic/whisper)
jarvis --text --force-route network      # test Ollama's network-repair mode
jarvis --text --force-route claude-down  # test Ollama's read-only mode
```

Voice options: `--voice <file.onnx>`, `--length-scale` (default 0.85; lower is faster, 1.0 is the voice's natural pace), `--speaker N` for multi-speaker voices, `--piper-bin` if auto-detection fails. Auto-detection tries `piper-tts`, then `piper`, and skips the unrelated `extra/piper` mouse tool.

Say "Jarvis, <request>" in one breath, or "Jarvis", wait for "Yes, sir?", then speak. After each reply Jarvis keeps listening for 8 s (`--follow-up-secs`), so you can give follow-up requests without the wake word. If background noise triggers it or it misses you, adjust `--vad-threshold` (default 0.012).

## Memory

`~/.local/state/jarvis/history/` (or `--history-dir`):

- `claude.md` is Claude's long-term memory: short Markdown notes, included in full with every request. Nothing is logged automatically. After each request Claude decides what's worth keeping and edits the file itself: facts, preferences, ongoing work, what it did on your machine, notable guest interactions, and a dated one-line-per-topic log of past conversations. Older material gets condensed rather than dropped. The file has a size budget (`--memory-kb`, default 12), and each request tells Claude the current size. Claude may reorganise it freely but can't delete it.
- `claude-archive.md` (created by Claude if needed) holds older details that don't fit the budget. It isn't loaded automatically; Claude searches it when you ask about something old.
- `ollama.jsonl` holds the offline model's `remember` notes and the network fixes it applied. Ollama can only append to it; Claude can only read it, and gets its latest entries with each request.
- The current conversation (last 6 exchanges, up to 30 minutes old) stays in RAM so follow-ups work; it's never written to disk. Guests only see their own part of it.

An old-format `claude.jsonl` is renamed to `claude-old-log.jsonl` on first start, and Claude's memory gets a one-time to-do to distill it.

### How the rules are enforced

`claude -p` runs with `--dangerously-skip-permissions`, so a prompt alone can't stop it from doing something. Enforcement has three layers:

1. The system prompt states the rules.
2. `--settings` deny rules block `sudo`/`su`/`doas`/`pkexec`/`run0`.
3. `history::Guard` snapshots the memory files before every Claude run. Afterwards it restores `claude.md` if it was deleted and reverts any change to `ollama.jsonl` or `guest_flags.jsonl`.

### Deletion sandbox

Claude may only delete, move or rename files and directories it created itself. This is enforced by the kernel, not by asking nicely:

- Jarvis starts `claude` through a small helper. The helper installs a **seccomp filter** that is inherited by everything Claude runs (bash, rm, python, node, ...).
- Every create, delete and rename syscall is sent to the helper first. Created paths are recorded in `~/.local/state/jarvis/created_files.txt`. The helper carries out deletes and moves of listed paths itself and refuses everything else with `Operation not permitted`. Claude is told to give you the command instead.
- Editing and overwriting files still works, including atomic saves (temp file + rename). Overwriting one of your files doesn't make it Claude's.
- Claude can read the list but not write it. You can edit it by hand, e.g. to give Claude permission to clean something up.
- `ollama.jsonl` is write-protected the same way.
- Claude Code's own state (`~/.claude*`, `~/.cache/claude`, `~/.local/share/claude`, `/tmp/claude*`) is exempt, since Claude Code manages it itself. The auto-updater is disabled for Jarvis's runs.
- Blocked attempts show up as `[sandbox] blocked ...` lines in the log (`journalctl --user -u jarvis`).
- The filter sets no-new-privileges, so `sudo` and other setuid programs can't elevate inside Claude's runs at all.
- If the filter can't be installed, Jarvis refuses to run Claude rather than run it unsandboxed.

Ollama never gets a shell. Every command it can trigger is a fixed argv in `src/tools.rs`, run without a shell, and its arguments are checked against a strict pattern.

## Layout

```
src/main.rs     listen loop, routing, fallback logic
src/forced.rs   canned replies that skip the models (edit FORCED_RESPONSES)
src/audio.rs    cpal capture + energy VAD segmenter + resampler
src/stt.rs      whisper-rs transcription + wake-word matching
src/voice_id.rs speaker verification (sherpa-onnx), pitch-based gender guess, --enroll
src/net.rs      "ping Claude", then decide: your network vs Anthropic
src/claude.rs   claude -p invocation and system prompt
src/ollama.rs   Ollama /api/chat tool-calling loop and system prompts
src/tools.rs    Ollama's tools (read-only + allowlisted fixes)
src/history.rs  context files + Guard
src/sandbox.rs  seccomp deletion sandbox + created-files ledger
src/speech.rs   Piper synthesis + cpal playback + markdown stripping
```
