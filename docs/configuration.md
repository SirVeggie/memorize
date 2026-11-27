# Configuration

## Files

For a first setup, see the [README](../README.md#quick-start).

- `server/`: Memorize itself. `main.py` (entry), `core.py` (config, workers, admission), `scheduler.py` (memory
  decisions), `speech.py` (STT/TTS API), `converse.py` (speech-to-speech conversations), `fronts.py` (the LLM,
  decision and embedding APIs), `auth.py` and `admin.py` (keys, login, web UI API), `machine.py` (what's Windows-specific),
  `gpu_warmer.py` (keep-warm), `ui/` (the web UI, and `talk.html`, the conversation demo).
- `config.yaml`: the speech models, memory budget, sets and the port. It includes two per-machine files (not in
  git, both optional): `llm.yaml`, the LLM models, and `local.yaml`: paths (macros), decision and embedding models,
  their sets and footprints, the conversation LLM; it overrides `config.yaml`. Start from `llm.example.yaml` and
  `local.example.yaml`.
- `workers/`: the speech workers, each with its own venv: `stt/` (Moonshine on the CPU, Qwen3-ASR through
  llama.cpp's `llama-server`), `tts/` (Kokoro, VoxCPM2, ZONOS3-Mini), `post/` (LavaSR upsampling).
- `guides/`: Markdown guides for each speech model, served by `/stt|tts/v1/models/{id}`.
- `tools/import_llama_swap.py`: converts a llama-swap config into `llm.yaml`.
- `tools/lora/`: making a VoxCPM2 voice LoRA from a character's voice lines (download, split, pick clips, train); see [its README](../tools/lora/README.md).
- `state/` (not in git): learned footprints, pinned sets, API keys and the login.

The LLMs run llama.cpp's `llama-server` with models in the folder the `models` macro names (set it in `local.yaml`);
embedding servers are separate projects with their own venv. Runs on Windows and Linux.

Models load on their first request (nothing is preloaded, so the VRAM stays free until then) and unload after
`ttl` seconds idle (`config.yaml`: 2 hours; the LLMs 4 hours, from `llm.yaml`). A model can set its own.
If a request fails because a worker broke (it lost the GPU after a driver reset, or stopped answering), the worker
is marked and the next request restarts it.

### Config changes

`config.yaml` and the files it includes are watched (every 2 s), and a change is applied as soon as it loads: new
and edited models, descriptions, timers, sets, the budget and footprints. A loaded model keeps running on the
launch settings it was started with (command, working folder, environment, health path, CPU priority, RAM limit);
the Models tab marks it "config changed" until it is unloaded and loads again. A changed `ttl` applies to a loaded
model at once, unless its timer was set in the web UI. A model that is removed unloads once its requests are done.
If the file doesn't load (a YAML or config error), the last good config stays in use and the web UI shows the error.
`listen`, `cors`, `keepWorkers`, `keepWarm` and `converse` are read only at start: the web UI says when one of them
changed and needs a restart. `POST /admin/config/reload` (admin `models` all) reloads at once.

## Memory scheduling

Before any model loads, `scheduler.py` checks that its footprint fits under the VRAM ceiling and leaves
`ram_reserve_gb` of RAM available (`budget` in `config.yaml`; its values can differ per system, `{windows: ..., linux:
...}`). The ceiling counts the whole card, the desktop included: 19.5 GB on Windows, past which it starts paging GPU
memory, and 23 GB on Linux, which doesn't page (an allocation past the card fails instead); its desktop takes ~0.4 GB
with the windows closed, plus the driver's ~0.4 GB. If it doesn't fit:

1. Loaded models are evicted: idle ones first, then models of lower-priority **sets**, longest idle and quickest to
   reload first. Models with requests in flight, or in a **live** set, are never evicted. A model that is another
   choice for the same role in a set (one big LLM for another, one voice LLM for another) may replace it.
2. If that isn't enough, the set's `on_full` decides: `fallback` (the model's `fallback`, e.g. `zonos3-mini-cpu`,
   `moonshine-medium` for `qwen-asr-0.6b`), `wait` (up to `wait_s`), or `refuse` (503 with `Retry-After`).

Footprints are peaks plus a margin, so a load may evict a model when it would in fact have fit. Two ways around that:
- **Force load** in the web UI (or `POST /admin/load` with `"force": true`) evicts nothing and loads past the ceiling;
  if the card runs out of memory, that model just fails to load and the others stay. While it's past the ceiling, the
  monitor doesn't unload idle models on its account.
- `try_first: true` (in `budget`, or on a set, which wins) does the same for every load that would evict for VRAM, as
  long as its footprint (without the margin) fits on the whole card: only if that load fails are the evictions made and
  the load tried again. A load that runs out of memory may take as long as a normal load before it fails. Linux only,
  in effect: Windows pages GPU memory instead of failing, so a load past the ceiling there succeeds but runs slowly.

The other way round, a model can run on the CPU and bring in a faster copy under high demand: its `burst` names a
model in another slot (e.g. `sv-embed` for `sv-embed-cpu`). When `burstAt` requests (default 2) are in flight on it,
or an embedding request carries `burstBatch` inputs or more, the burst model is loaded in the background, by the same
rules as any load (so not while a live set or a higher priority holds the room; after a refusal it's tried again a
minute later). The big batch that set it off waits for that load (on a 3090, sv-embed loads in ~9 s and does a
32-image batch in ~2 s, where the CPU takes ~50 s) and runs on the CPU only if it's refused; other requests keep going
to the CPU meanwhile. Once it's up, big batches go to it and spill-over goes to whichever has fewer requests waiting;
it unloads by its own `ttl`.

Sets (`sets:` in `config.yaml` and `local.yaml`) group models that work together, with a priority, e.g.
realtime-voice (90) > a big-LLM set (70) > image-processing (50); models in no set get 30. A set is:
- `live` while speech runs: a stream open on one of its `live` models, or a request to one in the last 60 s. A live
  set's models are protected, so for example a large LLM is refused during a conversation.
- `active` when any member was used in the last 5 minutes: only a higher priority may evict its models.
- `pinned` from the web UI (Pin / Release): active until released, and its models load right away (each role's
  first alternative, or what's already loaded for it).
- `idle` otherwise: its models are the first to go.

`warm` lists models whose requests load the rest of the set in the background, into free or idle room only.
realtime-voice has none, since STT is used for much besides conversations: pin it to load gemma-12b-voice and voxcpm2
with the STT model. A set may raise its own `vram_ceiling_gb` (large-llm: 23 GB,
since one big model alone on the card runs fine; Windows' 19.5 GB limit is about many processes sharing it).

Footprints are learned: the peak VRAM and private RAM each model used while loaded, saved in `state/footprints.json`,
separately per system (Windows counts CUDA's host memory as the process's own, so its RAM figures are far higher).
Until a model has been measured, `footprints:` in `config.yaml` or, for LLMs, the size of its GGUF files plus its
context is assumed. **Reset size** on an unloaded model in the web UI (or `POST /admin/footprint/reset`) forgets a
learned footprint, e.g. one measured while the model leaked. When something outside Memorize (a game) pushes the card past the ceiling, idle models are unloaded.
Likewise when available RAM drops below `ram_low_gb` (3 GB): idle models are unloaded, the biggest RAM users first,
before the system has to swap.

### VRAM reservations

A program on this machine that needs VRAM at a moment it can name (Sunshine starting a stream, a game, another model
server) can reserve it: `POST /admin/vram/reserve` (see [the API](api.md#vram-reservations)). Its key's `vram` admin
level caps its priority: `low` (40) and `high` (80), set in `budget.reserve_priority` against the sets' priorities,
and `max`, which outranks every set. Memorize takes the room from under the ceiling:

- If it isn't free, the reservation unloads what its priority outranks: idle models, models of lower-priority sets and
  lower reservations, never a live set or a model with requests in flight. `max` takes whatever it must, in-flight
  requests included. If that can't free enough, it's refused (409) and nothing is unloaded.
- While it's held, loads leave its room free. Its program's VRAM is measured from its `usage` source: listed pids
  (with their children), a process name (found again each time, so a restart or a process outside the caller's tree
  counts), or a local URL that reports it; else its `pid` and children. So its VRAM isn't counted twice: a fixed
  reservation (`gb`) shrinks by what the program takes after it was made, and a **dynamic** one is the program's use
  plus `headroom_gb`, at least `initial_gb` in all while the program starts, until its VRAM has grown and then held
  level for `settle_s` (10 s), or for `initial_s` (120 s) at most.
- Its program can ask for more (`POST /admin/vram/resize`): admitted by the same rules at its priority, or refused
  with the reservation left as it was. Giving some back is always accepted.
- It ends when the program exits, when it's lifted (`gb: 0`), or when it's taken back. It's kept across restarts.
- A load of a higher priority can take it back like an idle model: first its `release` method (a POST to a local URL,
  a command, a signal to its pid, or `drop`: the reservation just ends), then, if the program hasn't let go within
  `grace_s`, its `kill` method, and SIGKILL if a signal didn't stop it. Below `max` both methods are required.
- **Release** and **Kill** on the Overview tab do the same by hand. There, **other apps** under the VRAM budget opens
  the per-process detail: every other program on the card, which reservation it belongs to, and what no process
  accounts for (the driver's reserve).

Sunshine reserves dynamically at `max` through `tools/sunshine-prep.sh`: its own use (measured by process name) plus
0.2 GB, and 0.75 GB in all while a stream starts (a 4K 60 Hz stream held at 0.48 GB). So starting a stream on a full card unloads a model rather than the
stream failing for want of encoder memory, and once the encoder has settled only 0.2 GB more is kept for it. In `~/.config/sunshine/sunshine.conf`:

```ini
global_prep_cmd = [{"do":"/path/to/memorize/tools/sunshine-prep.sh","undo":"/path/to/memorize/tools/sunshine-prep.sh 0"}]
```

The script takes the initial and headroom sizes as arguments (`sunshine-prep.sh 0.75 0.2`) and reads its key from
`state/sunshine.key` (a key with admin vram: max and no models). The reservation lasts while the Sunshine app runs
until the app is quit; its
release drops it and its kill restarts Sunshine (`tools/sunshine-restart.sh`, through Hyprland when it runs): the
stream ends and the encoder's VRAM is freed, but Sunshine is back within seconds for the next connection.

A model that waits for another one's load (loads go one at a time) has its GGUF files read ahead meanwhile, and a set
being warmed has all its members' files read at once, so each load finds them in the OS file cache: read cold from a
SATA SSD, a 5.6 GB GGUF takes ~11 s. It's skipped when the RAM to cache them isn't free beyond the reserve.

On Linux, each worker starts with `oom_score_adj` 300, so if RAM still runs out the kernel stops a worker (reloaded on
its next request) before the desktop. With a systemd user session each worker also runs in its own unit,
`memorize-<model>-<port>.service` (a `.scope` with `keepWorkers` off), capped at `worker_ram_max_gb` (12 GB; a model's `ramMax` overrides it) plus a quarter
of that in swap; past it the kernel stops that worker rather than the system swapping. Its own scope also means
systemd-oomd, under memory pressure, stops that one worker, not the service that runs Memorize (Keeper here, with
Scribe in it). Memory-mapped model files don't count against the cap the same way (the kernel drops them first).
`cpuPriority: low` (or `idle`) runs a worker below normal CPU priority (Linux nice 10 / 19, set absolutely; Windows
below-normal / idle class), e.g. CPU embeddings, whose bulk runs take every core.

### Workers that survive a restart

With a systemd user session (`keepWorkers.enabled`, on by default), the user's systemd starts each worker as a
transient service rather than Memorize starting it as a child, so restarting Memorize (or stopping the Keeper process
that runs it) leaves the loaded models in memory. `state/workers.json` lists them with their port, pid and a
fingerprint of their config and code (the model's settings, and the size and time of the files its `cmd` names: for
a Python script, every `.py` beside it). At start Memorize adopts each one whose fingerprint still matches and that
answers its health check, and stops the rest; an adopted worker keeps its ttl from the moment of adoption. In the
service `server/worker_guard.py` runs the worker and watches `state/workers/heartbeat`, which Memorize touches every
10 s: once it's older than `keepWorkers.grace` (300 s), the guard stops the worker, so a Memorize that is gone for
good doesn't leave VRAM held. A worker's output goes to `state/workers/<unit>.log`, which Memorize copies into its own.
`POST /unload` and idle ttl still stop workers as before. `systemctl --user list-units 'memorize-*'` shows them.

## LLMs

Each LLM in `llm.yaml` (and `llm:` in `local.yaml`) is a `llama-server` that Memorize starts on a free local port.
Unlike llama-swap, each LLM has its own slot: several stay loaded side by side when they fit, and the scheduler
decides. The config reads like llama-swap's: `${name}` macros (top-level `macros:` or a model's own, also nested),
a `cmd` string, `ttl`, `aliases`, `env`; `${PORT}` is the model's port. `llm.defaults` applies to every LLM.
To re-import from a llama-swap config (then put `${llama_server}` and `${models}` back in, see the per-machine paths under Setup notes):

```powershell
.venv\Scripts\python.exe tools\import_llama_swap.py <llama-swap config.yaml> --cwd <llama-swap's working directory>
```

## Keep-warm

An idle GPU drops to low clocks within seconds, and the next request runs slowly until the driver clocks it back up:
VoxCPM2's first audio came ~330 ms after a pause instead of ~100 ms. While a conversation is active (a speech request in
the last 30 s, or a stream or conversation open) and a TTS model is loaded on the GPU, `server/gpu_warmer.py` runs a one-thread
spin kernel back to back, which holds the clocks up while using one SM of the card. It pauses within ~1 ms whenever a
GPU model works or loads (running beside one it would slow it ~16%, as the GPU time-slices between processes) and
resumes after. It costs ~120 W while it runs (the card at working clocks) and ~6% of a CPU core. Its process holds
its CUDA context (225 MB on Windows, 256 MB on Linux) even while paused, so it's stopped whenever no TTS model is on
the GPU: for the other models a first request ~0.3 s slower after a pause isn't worth that.
`keepWarm` in `config.yaml` (`enabled`, `duration`); `/running` shows whether it's running.

## Speech models

| Name | Group | Where | Notes |
|---|---|---|---|
| `moonshine-medium` (default, alias `moonshine`, `whisper-1`) | stt | `workers/stt/moonshine` | CPU. |
| `moonshine-small` | stt | `workers/stt/moonshine` | Lighter CPU model. |
| `qwen-asr-0.6b` (alias `qwen-asr`) | stt | `workers/stt/qwen-asr` | GPU, ~2.6 GB. Qwen3-ASR through llama.cpp's llama-server (started by the worker; model files in `${models}/asr`). More accurate than Moonshine and multilingual; whole recordings only, no live stream. Own slot `qwen-asr`, so it stays loaded next to Moonshine. Falls back to Moonshine when there's no room. |
| `kokoro` (default, alias `tts-1`) | tts | `workers/tts/kokoro` | GPU, CPU fallback. 28 English voices (`af_heart`, `am_michael`, `bf_emma`, ...; `a`/`b` = US/UK, `f`/`m` = female/male). `a,b` blends voices. |
| `kokoro-cpu` | tts | `workers/tts/kokoro` | Same model on CPU. |
| `voxcpm2` (alias `vox`, `voxcpm`) | tts | `workers/tts/voxcpm` | GPU, ~7.4 GB, 48 kHz, `streaming: native`. Voice design via the `instructions` field, cloning from `voices/<name>.wav` (+ optional `<name>.txt` transcript), voice LoRAs from `voices/<name>.lora` (`tools/lora`). Uses `torch.compile` through triton-windows; loading takes ~75 s. |
| `voxcpm-0.5b` (alias `vox-0.5b`) | tts | `workers/tts/voxcpm` | The first VoxCPM (0.5B, English and Chinese) in the same worker (`VOXCPM_MODEL`): 16 kHz, upsampled by LavaSR, `streaming: native`. Cloning from the same `voices/<name>.wav` clips, only those with a `<name>.txt` transcript; no voice design or style tags. |
| `voxcpm1.5` (alias `vox-1.5`) | tts | `workers/tts/voxcpm` | VoxCPM 1.5 (0.8B), the same as `voxcpm-0.5b` but 44.1 kHz, so no LavaSR. |
| `zonos3-mini` (alias `zonos`, `zonos3`) | tts | `workers/tts/zonos3` | GPU, ~2.5 GB, 44.1 kHz, first audio ~60 ms. The worker runs Zyphra's C++ server (`repo/servers/ggml`, built by `build-cuda.cmd` against the CUDA 12.9 toolkit unpacked in `cuda/`; weights in `repo/servers/ggml/gguf`) and adapts it: style tags become steering controls, `speed` sets the speaking-rate condition. 10 English voices, cloning from `voices/<name>.wav`. CPU fallback. |
| `zonos3-mini-cpu` (alias `zonos-cpu`) | tts | `workers/tts/zonos3` | The same on the CPU (`build-cpu.cmd`): no VRAM, first audio ~0.7 s, ~1.6× real time. |
| `kokoro-clean` | tts | variants | The base model's output upsampled to 48 kHz by LavaSR (~50 ms extra first audio). They share the base model's worker, so switching between e.g. `kokoro` and `kokoro-clean` never reloads. |

Slots: models in the same slot swap (one loaded at a time); each slot keeps its own model, so different slots stay loaded side by side. Every STT, TTS and LLM model has its own slot unless it names one (embedding models share the `embed` slot), so several speech models stay loaded when VRAM allows. Of the loaded STT (or TTS) models, only the one used last defends with its sets' priority; the others rank as priority 0 (idle after `active_window`), so they're the first to unload when a load needs room. A model with an open stream keeps its rank. A request that names no model goes to the speech model used last while it's loaded, else the group's default. `/running` shows each slot as `<group>:<slot>`, and `/unload?category=stt` unloads all STT slots (`stt:qwen-asr` just that one).

Variants and post processors: a model with `base:` shares that model's worker and inherits its settings; `post:` names a processor from the config's `post:` section. Post processors (`workers/post/lavasr`, ~0.5 GB VRAM) stay loaded next to the current TTS model and take streamed PCM over `WS /process?rate=<input rate>`, answering with `{"type":"ready","sample_rate":...}`, processed PCM, then `{"type":"done"}` after the client's `end`.

LavaSR modes: plain `lavasr` upsamples input below 44.1 kHz and keeps the original band (48 kHz VoxCPM2 output passes
through); `lavasr:rebuild` takes any input down to 16 kHz and lets LavaSR rebuild everything above 8 kHz (a clean-up for
grainy output); `lavasr:denoise` also runs LavaSR's denoiser first. The speech endpoint, the TTS stream and conversations
take a `post` setting, and a model name may carry the mode as a suffix for clients that only send `model`:
`voxcpm2+lavasr`, `voxcpm2+rebuild`, `voxcpm2+denoise`, `voxcpm2+none`.

Unknown voice names (such as OpenAI's `alloy`) fall back to the model's default voice.
`instructions` (OpenAI's voice/style field) is passed to the worker; VoxCPM2 uses it as a voice description, the others ignore it.

## Setup notes

Memorize runs on Windows and Linux. Memorize's own venv is `.venv` (Python 3.10, `requirements.txt`); Qwen3-ASR's
worker uses it too. Each other worker has its own venv, made from the `requirements.txt` next to it (Python 3.10;
Zonos' adapter 3.12). `tools/setup.py` makes them all with [uv](https://docs.astral.sh/uv/) (and clones Zonos' repo):

- **Per-machine paths** are macros, each with a `windows:` and a `linux:` value: the GGUF folder (`models`) and
  llama.cpp (`llama_cpp`, `llama_server`). `config.yaml` has defaults; set yours in `local.yaml`.
  A macro can also be a list of folders, searched in order: `models: {linux: [/mnt/fast/llm-models, ~/files/llm-models]}`
  makes each `${models}/…` path the first folder that has that file (else the last), so models on a faster disk
  load from it and the rest from the other.
  `${python}` in a command is the worker's own venv Python on either system.
- **Linux workers** run in their own process group and get SIGKILL if Memorize dies; GPU memory comes from NVML
  (`nvidia-ml-py`). On Windows they're in a job object, and GPU memory comes from the performance counters.
- `workers/stt/moonshine/.env`: Moonshine's settings (see `workers/stt/moonshine/server.py`).
- Kokoro needs `espeak-ng` on Linux (`pacman -S espeak-ng`).
- ZONOS3-Mini: build its C++ server in `workers/tts/zonos3/repo` with `build-cuda.sh` / `build-cpu.sh`
  (`.cmd` on Windows).
- Voice clips for cloning go in `workers/tts/<model>/voices/` (not in git).

## Adding a model

Add an entry to `config.yaml` (speech), `llm.yaml` (LLMs) or `local.yaml` (decision, embeddings) and save: it's picked up
without a restart (see below). A TTS worker needs to provide `GET /health`, `GET /voices` and `POST /synthesize`. The request is `{"chunks": [...], "voice", "speed", "options"}` and the response is streamed int16 PCM with an `X-Sample-Rate` header.
With `streaming: native`, `chunks` holds the whole input as one string and the worker should send audio as it generates it.
Give a TTS model `voices` and/or `voicesDir` so voice queries don't have to load it.
To add another streaming type, add a name to `STREAMING_MODES` (`core.py`) and a text-splitting function to `CHUNKERS` (`speech.py`).
