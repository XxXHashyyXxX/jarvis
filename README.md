# JARVIS

An always-listening voice assistant that runs entirely on your own machine. Say "Jarvis, …" and it transcribes your request locally with whisper, then hands it to a local model (default `qwen3.5:4b`) on Ollama. The model works through tools until the job is done:

| Situation | Mode | Tools |
|---|---|---|
| you're talking | **owner** | sandboxed `bash`, read/write/edit files, web search, page fetch, location, weather, calculator, timers/reminders, system status, media/volume, memory. Everything your normal user can do (no sudo), but it can only **delete or move files it created itself** |
| a guest is talking | **guest** | web search, page fetch, weather and calculator only, plus an append-only memory note. No access to your files or machine |
| your connection is down | **network repair** (first) | read-only diagnostics + allowlisted `nmcli`/`rfkill` fixes |

Replies are spoken with [Piper](https://github.com/OHF-Voice/piper1-gpl), a local neural TTS engine, and played back through cpal. After a network repair, Jarvis carries on with the original request: with web access if the fix worked, offline if it didn't.

## Setup (Arch)

```sh
sudo pacman -S alsa-lib cmake clang libseccomp ollama
sudo pacman -S libqalculate playerctl   # calculator (units, currencies) and media control
yay -S piper-tts            # or: pipx install piper-tts
systemctl enable --now ollama && ollama pull qwen3.5:4b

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

### Keeping it fast on a 6 GB GPU

The model has to fit in VRAM together with its context, or Ollama spills layers to the CPU and everything gets several times slower. While Jarvis is running, `ollama ps` should say `100% GPU`.

- Context is `--num-ctx 16384` by default. If `ollama ps` shows a CPU/GPU split, lower it (e.g. 12288). Old tool outputs are trimmed automatically when a request gets long.
- Halve the context's memory: `sudo systemctl edit ollama` and add
  ```ini
  [Service]
  Environment="OLLAMA_FLASH_ATTENTION=1"
  Environment="OLLAMA_KV_CACHE_TYPE=q8_0"
  ```
- Thinking is off by default (`--think off`): much faster replies. Try `--think on` if it fumbles multi-step jobs.
- The model is loaded onto the GPU at startup and kept there for `--keep-alive 1h` after each request (`-1m` = forever, at the cost of ~3.5 GB of VRAM held while you game). With `--features cuda`, whisper also needs some VRAM; whisper `base.en` is small, but if things spill, build without it.

## Voice ID (you vs. guests)

Jarvis recognises your voice whenever "Jarvis" is said. Follow-up requests belong to whoever said it.

| Before | Speaker | "Jarvis" | "Jarvis, ..." |
|---|---|---|---|
| you / nobody | you | "Yes, sir?" | answers |
| you / nobody | guest | greets them and says who he is | "Good evening, ma'am." + answers |
| guest | you | "Welcome back, sir." + report | "Welcome back, sir." + answer + "Also, I wanted to mention that ..." |
| guest | guest | "Yes, sir/ma'am?" | answers |

Guests are called "sir" or "ma'am" based on pitch (no title when unsure). They get help with general questions and web lookups, but in guest mode the model has no file or shell tools at all, and your memory file isn't shown to it. Requests you'd want to know about are flagged: your files and messages, changes to your machine, claiming to be you, and also anything rude, crude or weird. When you're back, Jarvis tells you what was asked, by whom and how long ago. Flagged requests go to `~/.local/state/jarvis/guest_flags.jsonl`, which the model can't write. Jarvis checks it whenever you say "Jarvis", reports what's there, then removes the reported lines, so reports survive restarts. To test, append a line and say "Jarvis":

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
jarvis --text --force-route network      # test network-repair mode
jarvis --text --force-route online       # skip the connectivity check
```

Model options: `--ollama-model` (any tool-calling model), `--num-ctx`, `--think on|off|auto`, `--keep-alive`, `--agent-timeout` (default 300 s per request), `--cmd-timeout` (120 s per shell command), `--max-rounds` (20 tool rounds).

Voice options: `--voice <file.onnx>`, `--length-scale` (default 0.85; lower is faster, 1.0 is the voice's natural pace), `--speaker N` for multi-speaker voices, `--piper-bin` if auto-detection fails. Auto-detection tries `piper-tts`, then `piper`, and skips the unrelated `extra/piper` mouse tool.

Say "Jarvis, <request>" in one breath, or "Jarvis", wait for "Yes, sir?", then speak. After each reply Jarvis keeps listening for 8 s (`--follow-up-secs`), so you can give follow-up requests without the wake word. If background noise triggers it or it misses you, adjust `--vad-threshold` (default 0.012).

## Everyday tools

- **Timers and reminders**: "remind me in 20 minutes to take the pizza out", "wake me at 7", "what timers do I have?", "cancel the pizza one". Stored in `~/.local/state/jarvis/reminders.json`, so they survive restarts; one that came due while Jarvis was off is announced as missed when it starts. When one fires, Jarvis speaks it and listens for a follow-up without the wake word. Only Jarvis writes the file (the model's shell can't).
- **Weather**: Open-Meteo, no API key. Your location comes from your IP unless you name a place.
- **Calculator**: `qalc` (percentages, units, currencies, dates). Without it, plain arithmetic still works.
- **System status**: battery and time left, CPU load and temperature, RAM, disks, GPU (`nvidia-smi`), uptime, and the top processes.
- **Opening things**: "open youtube", "open my Downloads folder", "open Spotify". Apps start outside the model's sandbox and as their own systemd unit, so restarting Jarvis doesn't close them. GNOME on Wayland doesn't let a background program raise windows, so Jarvis brings the new window to the front through the [Window Calls](https://extensions.gnome.org/extension/4724/window-calls/) extension. Install and enable it once (Extension Manager, or the website); without it things still open, just behind your current window.
- **Media**: play/pause/next/previous and "what's playing" through `playerctl`; volume and mute through `wpctl` (PipeWire).

## Memory

`~/.local/state/jarvis/history/` (or `--history-dir`):

- `memory.md` is the model's long-term memory: short Markdown notes, included in full with every request from you. Nothing is logged automatically. After each request the model decides what's worth keeping and saves it with `memory_note` (a line under a section; Log lines get the date automatically) or `memory_edit` (fix or condense). It has a size budget (`--memory-kb`, default 12) and each request shows the current size. The model may reorganise it but can't delete it. On first start, `claude.md` from the Claude version is copied here.
- `memory-archive.md` (created by the model if needed) holds older details that don't fit the budget. It isn't loaded automatically; the model greps it when you ask about something old.
- `ollama.jsonl` holds network-repair notes and the fixes applied. Only the repair mode's `remember`/`run_fix` tools append to it; otherwise it's read-only, and its latest entries come with each request.
- The current conversation (last 6 exchanges, up to 30 minutes old) stays in RAM so follow-ups work; it's never written to disk. Guests only see their own part of it.

### How the rules are enforced

A 4B model follows instructions less reliably than Claude, so the rules don't depend on the prompt:

1. The system prompt states the rules.
2. Tools are per mode: guests never get the shell or file tools, and network repair only gets fixed, allowlisted commands. A call to a tool the mode doesn't offer is refused.
3. Every shell command and file write runs under the seccomp sandbox below, which also sets no-new-privileges, so `sudo` and other setuid programs can't elevate.
4. `history::Guard` snapshots the memory files before every owner request. Afterwards it restores `memory.md` if it was deleted and reverts any change to `ollama.jsonl` or `guest_flags.jsonl`.

### Deletion sandbox

The model may only delete, move or rename files and directories it created itself. This is enforced by the kernel, not by asking nicely:

- Every `bash` call and every `write_file`/`edit_file` runs through a small helper. The helper installs a **seccomp filter** that is inherited by everything the command runs (bash, rm, python, ...).
- Every create, delete and rename syscall is sent to the helper first. Created paths are recorded in `~/.local/state/jarvis/created_files.txt`. The helper carries out deletes and moves of listed paths itself and refuses everything else with `Operation not permitted`. The model is told to give you the command instead.
- Editing and overwriting files still works. Overwriting one of your files doesn't make it the model's.
- The model can read the list but not write it. You can edit it by hand, e.g. to give it permission to clean something up.
- `ollama.jsonl` and `guest_flags.jsonl` are write-protected the same way.
- Blocked attempts show up as `[sandbox] blocked ...` lines in the log (`journalctl --user -u jarvis`), and every tool call is logged as `[tool] name {args}`.
- If the filter can't be installed, the command is refused rather than run unsandboxed.

## Layout

```
src/main.rs     listen loop, routing, fallback logic
src/forced.rs   canned replies that skip the models (edit FORCED_RESPONSES)
src/audio.rs    cpal capture + energy VAD segmenter + resampler
src/stt.rs      whisper-rs transcription + wake-word matching
src/voice_id.rs speaker verification (sherpa-onnx), pitch-based gender guess, --enroll
src/net.rs      is the internet up, and if not, why
src/ollama.rs   Ollama /api/chat tool-calling loop, system prompts, context trimming
src/tools.rs    the model's tools per mode (shell, files, memory, network fixes)
src/web.rs      web_search (DuckDuckGo), fetch_url (HTML to text), IP location, weather
src/desk.rs     system status, calculator, media and volume
src/reminders.rs timers/reminders storage and time parsing
src/history.rs  context files + Guard
src/sandbox.rs  seccomp deletion sandbox + created-files ledger
src/speech.rs   Piper synthesis + cpal playback + markdown stripping
```
