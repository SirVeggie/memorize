# Memorize

One server for the local AI models on this machine: speech to text, text to speech, LLMs, decision models and
embeddings. It starts
each model as its own worker process when a request needs it, unloads it when idle, and decides what may hold GPU
memory at the same time, so that loading too much never cripples the machine.

Everything is on one port, 6366 (MEMO on a phone keypad; `listen` in `config.yaml`): one base per type (`/stt/v1`, `/tts/v1`, `/llm/v1`,
`/decision/v1`, `/embed/v1`), all of them under `/v1`, and the web UI at `/ui`.

### One base per type, or `/v1` for all

Like OpenAI's API, `/v1` tells the kinds apart by the path: `/v1/chat/completions` (and every other LLM
path) goes to the LLMs, `/v1/systemone` to the decision models, `/v1/embeddings` to the embedding server, `/v1/audio/transcriptions` to STT and
`/v1/audio/speech` and `/v1/audio/voices` to TTS. The streaming WebSockets are `/v1/audio/transcriptions/stream` and
`/v1/audio/speech/stream`. `GET /v1/models` lists every model the key may use, each with a `type` (`llm`, `decision`,
`embed`, `stt`, `tts`; not an OpenAI field), and `?type=stt,tts` narrows it. A request that names a model goes to that
model's group whatever the path, so clients that reached a decision model as an LLM keep working.

### Decision models

Decision models (`decision:` in `local.yaml`) emulate TypeSafe's Jev: instead of writing text, they answer typed
questions about a `state` (`noul`: a yes probability; `choice`: one of named options with probabilities; `score`: a
level on an ordered scale) in one non-streamed request to `/decision/v1/systemone`. Memorize passes the request to the
model's own llama-server build, which implements the API. Keys get access to them as their own group.

Clients that fill a model menu from `/v1/models` (Open WebUI, say) would show every kind there, so give such a client
a per-type base (`/llm/v1`, `/tts/v1`, ...), whose lists hold only that type (also with `type`), or a key that may only
use that type: every model list holds only what the key may use. An LLM's own embeddings (llama-server's
`/v1/embeddings`) are at `/llm/v1/embeddings`; `/v1/embeddings` is the embedding server's.

Models load on their first request (nothing is preloaded, so the VRAM stays free until then) and unload after
`ttl` seconds idle (`config.yaml`: 2 hours; the LLMs 4 hours, from `llm.yaml`). A model can set its own.
If a request fails because a worker broke (it lost the GPU after a driver reset, or stopped answering), the worker
is marked and the next request restarts it.

Start it with `serve.cmd` (Windows) or `serve.sh` (Linux).

## Layout

- `server/`: Memorize itself. `main.py` (entry), `core.py` (config, workers, admission), `scheduler.py` (memory
  decisions), `speech.py` (STT/TTS API), `converse.py` (speech-to-speech conversations), `fronts.py` (the LLM,
  decision and embedding APIs), `auth.py` and `admin.py` (keys, login, web UI API), `machine.py` (what's Windows-specific),
  `gpu_warmer.py` (keep-warm), `ui/` (the web UI, and `talk.html`, the conversation demo).
- `config.yaml`: the speech models, memory budget, sets and the port. It includes two per-machine files (not in
  git, both optional): `llm.yaml`, the LLM models, and `local.yaml`: paths (macros), decision and embedding models,
  their sets and footprints, the conversation LLM; it overrides `config.yaml`. Start from `llm.example.yaml` and
  `local.example.yaml`.
- `workers/`: the speech workers, each with its own venv: `stt/` (Moonshine on the CPU, Qwen3-ASR through
  llama.cpp's `llama-server`), `tts/` (Kokoro, Chatterbox, VoxCPM2, ZONOS3-Mini), `post/` (LavaSR upsampling).
- `guides/`: Markdown guides for each speech model, served by `/stt|tts/v1/models/{id}`.
- `tools/import_llama_swap.py`: converts a llama-swap config into `llm.yaml`.
- `tools/lora/`: making a VoxCPM2 voice LoRA from a character's voice lines (download, split, pick clips, train); see its README.
- `state/` (not in git): learned footprints, pinned sets, API keys and the login.

The LLMs run llama.cpp's `llama-server` with models in the folder the `models` macro names (set it in `local.yaml`);
embedding servers are separate projects with their own venv. Runs on Windows and Linux.

## Web UI and access

`http://localhost:6366/ui` (or your reverse proxy's address). Log in with the password; the first one can only be
set on this machine itself (open the page on localhost, or run `.venv\Scripts\python.exe server\main.py set-password`).
Five wrong passwords from one address lock it out for 10 minutes. Sessions last 30 days.

- **Overview**: GPU and system memory (Memorize's share and other apps'), the VRAM budget split per model, what's
  loaded now, and the sets (Pin / Release).
- **Models**: every model by group, with state, VRAM and RAM, idle timer, and stats (requests, errors; first audio,
  real-time factor and audio for speech; tokens in and out, tokens per second and first token for LLMs). Load with a
  custom idle timer, unload, or change a loaded model's timer. Unloaded LLMs show their expected VRAM (`~`).
- **API keys**: create keys and pick what each may use: per group (STT, TTS, LLM, decision, embeddings) all models or a chosen
  few, and admin levels for three areas (below). A new key is shown once. Keys can be disabled,
  renamed, re-scoped or deleted, and each shows its usage: requests, errors, tokens, audio, per model and per day.
- **Activity**: recent requests (with the key that made them) and every scheduler decision.

Clients send a key as `Authorization: Bearer <key>` (or `X-Api-Key`; WebSockets can use `?token=`). Keys are stored
hashed in `state/keys.json`. A key without access to a group or model gets 403; no key or an unknown one, 401.
Browser pages on other origins (Scribe pages) can call the API with a key when their origin is in `cors` in
`config.yaml` (cookies are never sent cross-origin, so they still need the key).
The logged-in web UI needs no key: its session (the `X-Memorize-Session` header, or `?session=` on a WebSocket) may use
every model, which is how the talk page works.

## Memory scheduling

Before any model loads, `scheduler.py` checks that its footprint fits under the VRAM ceiling (`budget` in
`config.yaml`, 19.5 GB: past that, Windows starts paging GPU memory). If it doesn't:

1. Loaded models are evicted: idle ones first, then models of lower-priority **sets**, longest idle and quickest to
   reload first. Models with requests in flight, or in a **live** set, are never evicted. A model that is another
   choice for the same role in a set (one big LLM for another, one voice LLM for another) may replace it.
2. If that isn't enough, the set's `on_full` decides: `fallback` (the model's `fallback`, e.g. `zonos3-mini-cpu`,
   `moonshine-medium` for `qwen-asr-0.6b`), `wait` (up to `wait_s`), or `refuse` (503 with `Retry-After`).

Sets (`sets:` in `config.yaml` and `local.yaml`) group models that work together, with a priority, e.g.
realtime-voice (90) > a big-LLM set (70) > image-processing (50); models in no set get 30. A set is:
- `live` while speech runs: a stream open on one of its `live` models, or a request to one in the last 60 s. A live
  set's models are protected, so for example a large LLM is refused during a conversation.
- `active` when any member was used in the last 5 minutes: only a higher priority may evict its models.
- `pinned` from the web UI (Pin / Release): active until released, and its models load right away.
- `idle` otherwise: its models are the first to go.

`warm` lists models whose requests load the rest of the set in the background, into free or idle room only
(speech input warms realtime-voice's LLM and TTS). A set may raise its own `vram_ceiling_gb` (large-llm: 23 GB,
since one big model alone on the card runs fine; the 19.5 GB limit is about many processes sharing it).

Footprints are learned: the peak VRAM and private RAM each model used while loaded, saved in `state/footprints.json`.
Until a model has been measured, `footprints:` in `config.yaml` or, for LLMs, the size of its GGUF files plus its
context is assumed. When something outside Memorize (a game) pushes the card past the ceiling, idle models are unloaded.

## LLMs (`/llm/v1`)

Each LLM in `llm.yaml` (and `llm:` in `local.yaml`) is a `llama-server` that Memorize starts on a free local port.
Unlike llama-swap, each LLM has its own slot: several stay loaded side by side when they fit, and the scheduler
decides. The config reads like llama-swap's: `${name}` macros (top-level `macros:` or a model's own, also nested),
a `cmd` string, `ttl`, `aliases`, `env`; `${PORT}` is the model's port. `llm.defaults` applies to every LLM.
To re-import from a llama-swap config (then put `${llama_server}` and `${models}` back in, see Setup):

```powershell
.venv\Scripts\python.exe tools\import_llama_swap.py <llama-swap config.yaml> --cwd <llama-swap's working directory>
```

Endpoints: everything llama-server offers (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`,
`/completion`, `/apply-template`, `/tokenize`, ...). The model comes from the JSON body's `model`, a form field,
`?model=`, or the path `/upstream/<model>/<path>` (llama-swap's direct route). Without one, the loaded LLM is used if
exactly one is loaded, else `llm.default`. Also: `GET /v1/models` (the models the key may use, with `loaded`
and `type`),
`GET /running` and `GET /unload` (llama-swap's), `GET /health`. Token counts and speed come from each answer's
`usage` and `timings` (streamed or not) and show in the web UI, per model and per key.

## Embeddings (`/embed/v1`)

An embedding server (`embed:` in `local.yaml`) runs as a worker, e.g. on the GPU with a CPU `fallback` for when
there's no room. Every path goes through to it: OpenAI's `POST /v1/embeddings` (text), its own `POST /embed` (text and images) and llama.cpp's `POST /embedding`
(so `/embed/v1/embeddings`, `/embed/embed`, `/embed/embedding`, as far as the server has them). `GET /v1/models` lists the
embedding models. `/health` answers without loading it. Memorize checks the client's key, so the worker can run without one.

## Speech endpoints (`/stt/v1`, `/tts/v1`)

Each is under `/v1` too, see above.

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | No auth. The loaded models per group. |
| GET | `/running` | Admin. Loaded workers, ports, idle time. |
| POST | `/unload` | Admin. Stops workers. `?category=stt` or `tts` stops just one group. |
| GET | `/stt/v1/models`, `/tts/v1/models` | The models the key may use, with `features`, `streaming` and `tags`. |
| GET | `/stt/v1/models/{id}`, `/tts/v1/models/{id}` | One model (id or alias), plus `guide`: Markdown on what it supports and how to use it. |
| POST | `/stt/v1/audio/transcriptions` | OpenAI multipart (`file`, `model`, `response_format`). |
| WS | `/stt/v1/stream?rate=16000&model=...` | PCM16 mono frames in, `partial` / `final` JSON out. Send `stop` to flush. |
| GET | `/tts/v1/audio/voices?model=...` | `{"voices": [...], "default": "..."}` from `config.yaml`. Doesn't load the model. Unknown model is a 404; no model means the loaded one. |
| POST | `/tts/v1/audio/speech` | OpenAI JSON: `model`, `input`, `voice`, `response_format` (mp3, opus, aac, flac, wav, pcm), `speed`, `stream`. |
| WS | `/tts/v1/stream?model=...&response_format=...` | Text in as it arrives (LLM tokens), audio out while text is still coming. See below. |

Admin API: the web UI's session may do everything; a key needs the admin level for the area. "Included" means the
models the key may use (post processors count with any TTS access).

| Area | Levels | Allows |
|---|---|---|
| `stats` | none / included / all | `GET /admin/status`, `GET /running`. With included: only those models, their requests (other keys' names hidden), decisions and sets. |
| `models` | none / included / all | `POST /admin/load {"model", "ttl"}` (in the background through the scheduler; `ttl` in seconds, 0 = never), `POST /admin/unload {"model"}`, `POST /admin/ttl {"model", "ttl"}`, `POST /unload`. `POST /admin/sets {"name", "active"}` needs all. |
| `keys` | none / read / write | read: `GET /admin/keys`, `DELETE /admin/keys/{id}`. write: also `POST /admin/keys {"name", "access", "admin"}`, `POST /admin/keys/{id}` (changes, or `"reset_stats": true`) and changing the password. |

`access` maps groups to model lists: `{"llm": ["*"], "tts": ["kokoro"]}`; `admin` maps areas to levels:
`{"stats": "included", "models": "none", "keys": "read"}` (`true` = all of it). A key can only give out what it has
itself: a key it creates or changes gets no models and no admin levels beyond its own, and it can't change or delete a
key that has more access than it does. The web UI can do anything.

Picking a model: the `model` field (form, JSON, or `?model=` on the WebSocket). A missing or unknown name uses the
loaded model, else the group's default. Each response names the model that answered in `X-Model`.

TTS streaming: `"stream": true` sends audio while it is being made. How depends on the model's `streaming` setting, which `/tts/v1/models` also reports:
- `sentence`: the model can't stream by itself. Memorize splits the text into sentences, with a short first chunk, and sends each one as soon as it is done. Kokoro and Chatterbox.
- `native`: the model streams audio mid-sentence by itself, so it gets the whole text in one piece. VoxCPM2.
`pcm` is raw 16-bit mono; its rate is in `X-Sample-Rate` (24000 for Kokoro and Chatterbox, 44100 for ZONOS3-Mini, 48000 for VoxCPM2 and the `-clean` variants).
Tags: `/tts/v1/models` lists each model's `tags`. A style tag like `[whispering]` stays on for the rest of the input, because Memorize repeats it on every following chunk. Another style tag replaces it, and `[normal]` turns it off (`[normal]` is removed before the text reaches the model). Sound tags like `[laugh]` are one-off and not repeated.
Extra JSON fields go to the worker as options. Chatterbox, for example, takes `temperature`, `top_p`, `top_k` and `repetition_penalty`.

### Model settings

Every speech model publishes what a client may set besides the text and voice as `settings` in its model info: a
JSON Schema object whose properties are request fields (`speed`, `instructions`, model options; for STT the upload's
form fields and the stream's query parameters), from `settings:` in `config.yaml`. Memorize checks every request
against it (`server/settings.py`): values are converted where unambiguous (`"0.7"` → 0.7), and an out-of-range or
unknown setting is a 400 naming it (header `X-Memorize-Setting`; `"setting"` in a stream's error message). Standard
OpenAI fields a model doesn't take (`speed` on Chatterbox, `language` on Moonshine) are ignored, as before.

Keywords starting with `x-` are UI hints that never change what is accepted: `x-control` (slider, number, toggle,
select, segmented, text, textarea), `x-step`, `x-ends` (labels at a slider's two ends), `x-unit`, `x-scale` (log),
`x-group`, `x-advanced`, `x-order`, `x-hidden` (API only, not for a form) and `x-in` (`request` and/or `stream`).
Zonos' `steering` (`{"pace": -1, "happy": 3}`) is a set of sliders the worker maps onto its raw `controls` with
Zonos' own table; Qwen3-ASR's `language` pre-fills its answer's language header, so it's a real hint.

```bash
curl http://localhost:6366/tts/v1/audio/speech -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"kokoro","input":"Hello there.","voice":"af_heart","response_format":"mp3","stream":true}' -o hi.mp3
```

### TTS input streaming (`WS /tts/v1/stream`)

For LLM replies: send tokens as they arrive and get audio back before the reply is finished. Memorize decides where to cut the text. It waits for a sentence end (punctuation plus a space, or a line break, but not "St." or "3.5"), keeps the first chunk short, and packs later sentences into larger chunks (100 → 150 → 225 → 300 characters) for smoother speech. It does this for every model while text is still arriving, since no model takes text mid-generation. Once the turn's text is complete (`"end": true`), a `native` model gets all of the rest in one request, as `/speech` does, and speaks it as one continuous take: text sent in one message with `"end": true` is never cut. One connection carries any number of turns (replies), played in order; each turn is its own audio stream.

Client → server (JSON text frames):
- `{"type":"config", "model", "voice", "speed", "response_format", "instructions", ...}` applies to turns started afterwards. Other fields are model options, as on `/speech`. The same settings work as query parameters. Answered with `{"type":"config", ...}` showing the current settings.
- `{"type":"text","text":"..."}` appends text, starting a turn if none is open. It can carry `"flush": true` and `"end": true`.
- `{"type":"flush"}` speaks the text received so far, even a fragment, and keeps the turn open (e.g. while the LLM calls a tool).
- `{"type":"end"}` means no more text for this turn; the rest is spoken.
- `{"type":"cancel"}` stops the current and queued turns at once.

Server → client:
- `{"type":"ready"}` on connect.
- `{"type":"start","turn":n,"model","format","sample_rate"}` before a turn's audio.
- Binary frames: the turn's audio in `response_format` (default mp3), one continuous stream per turn.
- `{"type":"done","turn":n}` once the turn's audio is all sent; `"cancelled": true` after a cancel, `"error": true` after `{"type":"error","turn":n,"message"}`.
- `{"type":"error","message"}` without a turn for a bad message; the connection stays open.

Audio is sent faster than real time, so a client should buffer it and, on cancel, also drop what it has buffered. A bad key closes the handshake (4401; 4403 for a key without access).

## Conversations (`WS /v1/audio/conversation`)

Speech in, speech out, in one connection: Memorize runs the STT model, the LLM and the TTS model itself, so a client
only streams its microphone and plays what comes back (also at `/s2s/v1/conversation`). A demo client is at
`/ui/talk.html` (behind the web UI's login). The models are settings, so a smaller LLM or a faster TTS model can be
tried for less latency; the defaults are `converse:` in `config.yaml` (Qwen3-ASR, VoxCPM2) and `local.yaml` (the LLM; else the LLM
group's default). The key
must be allowed all three.

A conversation outlives its connection: a client that passes the same `conversation` id (any text it picks) when it
connects again goes on with the same history, for 12 hours after the last connection closed (in memory, per key). A
reply cut off by closing stays in the history as far as it was heard.

What it does to answer sooner (`server/converse.py`):
- **End of speech**: a voice detector (loudness over the tracked noise floor; use a headset or an echo-cancelled mic).
  A turn ends after `end_ms` of silence when its transcript ends a sentence, after `end_ms_long` when it trails off
  ("and...", no closing punctuation). A transcript that's empty or only "um" is not a turn.
- **Loudness gate**: the level of each answered turn is kept (the last 20, not reset by time or by `reset`); from the
  second one on, sounds more than `gate_db` under their median aren't speech, so a murmur from across the room or a
  quiet TV doesn't start a turn. After each answered turn the server sends `{"type":"level","speech_db"}`; a client
  that passes it back as `speech_db` on its next connection starts with the gate on (it counts as three turns).
- **Short sounds**: an utterance needs `min_sound_ms` of unbroken sound (a 20 ms dip allowed). A knock or a bump is
  shorter; even "yeah" is longer. Shorter ones are dropped before they're transcribed.
- **Partial transcripts** while the user talks (`partial_ms`), by transcribing the utterance again.
- **Speculation**: at a pause of `speculate_ms` the utterance is transcribed and the reply starts, LLM and TTS, with
  its audio held back. When the pause ends the turn and the transcript means the same (hesitations aside), the audio
  plays at once; when the user says more, it's thrown away.
- **Streaming**: the TTS speaks the reply while the LLM writes it, cut as the TTS stream cuts (the first piece may end
  at a clause), with the model's own streaming mode and style tags (`expressive` tells the LLM about them).
- **Fillers**: phrases rendered in the session's voice when it opens. When the reply's first audio isn't there
  `filler_wait_ms` after the turn ended, one plays (a question gets "Hmm."-like ones, a statement "Okay."-like ones), then `filler_gap_ms` of silence before
  the reply, as a person would pause.
- **Backchannels** (off by default): "Mm-hm." in a long pause while the user is still talking.
- **Barge-in**: the reply plays on while the user talks over it. After `barge_ms` of their speech it's transcribed
  (and again at every partial); once the transcript is a real interruption (two words besides "yeah", "mm-hm" and the
  like, or a word like "stop" or "wait"), the client drops its audio and the reply stays in the LLM's history only as
  far as it was heard. "Hmm", "yeah" or noise over a reply isn't a turn and doesn't stop it.
- **Keep-warm** holds the GPU clocks up for the whole conversation (see below).

Settings, as query parameters (`?token=...&voice=myvoice&end_ms=500`) or `{"type":"config", ...}`: `stt`, `llm`,
`tts`, `voice`, `speed`, `instructions` (the TTS voice description), `post` (a post processor for the voice: `lavasr`,
`lavasr:rebuild`, `lavasr:denoise`; `none` for none; default: the model's own), `tts_options`, `stt_options`, `llm_options`
(objects; as JSON text in a query), `system` (the LLM's instructions), `expressive`, `language` (a hint for the STT
model, e.g. `en`; empty detects it), `rate` (the microphone's sample rate, default 16000), `out_rate` (the audio sent
back, default 24000), `vad_db` (10), `gate` (true), `gate_db` (18), `speech_db` (see below), `end_ms` (600), `end_ms_long`
(1200), `speculate` (true), `speculate_ms` (240), `partials` (true), `partial_ms` (700), `early_clause` (true),
`barge_in` (true), `barge_ms` (300), `deaf` (false: ignore the mic while speaking, for a speaker without echo
cancellation; it turns barge-in off), `min_sound_ms` (250: the continuous sound an utterance needs; knocks are shorter), `fillers` (true),
`filler_wait_ms` (300), `filler_gap_ms` (600: silence between a filler and the reply), `filler_phrases` (`{"question": [...], "statement": [...]}`),
`backchannel` (false), `backchannel_ms` (460), `backchannel_phrases`, `max_history` (40 messages). TTS and STT
options are checked against those models' `settings`; a bad value closes the handshake (4400), or is an error message
on a config message.

Client → server:
- Binary frames: the microphone, PCM16 mono at `rate`, continuously (silence included, so the detector can tell).
- `{"type":"text","text"}`: a typed turn. `{"type":"commit"}`: the user's turn ends now (push to talk).
- `{"type":"interrupt"}`: stop speaking. `{"type":"reset"}`: forget the conversation. `{"type":"config", ...}`.

Server → client:
- `{"type":"ready","stt","llm","tts","turn","history",...}` (`history`: the kept conversation's messages), then `{"type":"status","loading":model}` while models load and
  `{"type":"status","ready":true}` once the fillers are rendered.
- `{"type":"speech","speaking":true|false}` from the voice detector.
- `{"type":"transcript","text","final":false}` (partials), then `"final":true,"turn":n` for the turn; `"ignored":true`
  when it's not answered (noise, a hesitation, "mm-hm" over a reply).
- `{"type":"speculation","state":"started"|"used"|"discarded","text","why"}`.
- `{"type":"audio","turn","kind":"reply"|"filler"|"backchannel","text","rate"}` before each piece of audio, then
  binary frames: PCM16 mono at `out_rate`, faster than real time (the client queues them).
- `{"type":"reply","turn","delta"}`: the reply's text as the LLM writes it.
- `{"type":"clear"}`: drop everything queued at once.
- `{"type":"reply_done","turn","text","timings"}`; with `"interrupted":true,"heard"` after a barge-in, `"silent":true`
  when the LLM chose not to answer. `timings` are milliseconds after the end of the user's speech: `end_detected`,
  `stt`, `start` (when the reply began; negative when speculated), `llm` (first token), `chunk` (first text for the
  TTS), `tts` (first audio made), `filler`, `sent` (the reply's first audio sent), `first_audio`, `reply_audio`, and
  `speculated`.
- `{"type":"error","message"}`.

Not built yet, worth trying:
- **Predicting the rest of the sentence**: when a partial transcript trails off, have the LLM complete the user's
  sentence and start the reply to that, kept if the final transcript matches. Today the speculation waits for a pause.
- **A real voice detector** (Silero VAD), for noisy rooms, echo and soft speech, and an end of turn judged by a small
  model ("is this turn finished?") instead of punctuation.
- **Prefilling the LLM** with the partial transcript while the user talks (the prompt is mostly cached already, so
  this matters more for long turns).
- **Fillers that fit**: have the LLM pick or write the filler (or its first words) instead of the question/statement
  rule, and continue the reply in the filler's voice.
- **Streaming STT** for the partials (Moonshine streams; Qwen3-ASR transcribes the whole utterance each time).

## Keep-warm

An idle GPU drops to low clocks within seconds, and the next request runs slowly until the driver clocks it back up:
VoxCPM2's first audio came ~330 ms after a pause instead of ~100 ms. While a conversation is active (a speech request in
the last 30 s, or a stream or conversation open) and a GPU model is loaded, `server/gpu_warmer.py` runs a one-thread
spin kernel back to back, which holds the clocks up while using one SM of the card. It pauses within ~1 ms whenever a
GPU model works or loads (running beside one it would slow it ~16%, as the GPU time-slices between processes) and
resumes after. It costs ~120 W while it runs (the card at working clocks), 225 MB of VRAM and ~6% of a CPU core.
`keepWarm` in `config.yaml` (`enabled`, `duration`); `/running` shows whether it's running.

## Speech models

| Name | Group | Where | Notes |
|---|---|---|---|
| `moonshine-medium` (default, alias `moonshine`, `whisper-1`) | stt | `workers/stt/moonshine` | CPU. |
| `moonshine-small` | stt | `workers/stt/moonshine` | Lighter CPU model. |
| `qwen-asr-0.6b` (alias `qwen-asr`) | stt | `workers/stt/qwen-asr` | GPU, ~2.6 GB. Qwen3-ASR through llama.cpp's llama-server (started by the worker; model files in `${models}/asr`). More accurate than Moonshine and multilingual; whole recordings only, no live stream. Own slot `qwen-asr`, so it stays loaded next to Moonshine. Falls back to Moonshine when there's no room. |
| `kokoro` (default, alias `tts-1`) | tts | `workers/tts/kokoro` | GPU, CPU fallback. 28 English voices (`af_heart`, `am_michael`, `bf_emma`, ...; `a`/`b` = US/UK, `f`/`m` = female/male). `a,b` blends voices. |
| `kokoro-cpu` | tts | `workers/tts/kokoro` | Same model on CPU. |
| `chatterbox-nano` (alias `nano`) | tts | `workers/tts/chatterbox` | GPU. Voice `default`, or any `voices/<name>.wav` (5-10 s clean clip). Supports `[laugh]`, `[sigh]`, `[chuckle]`. |
| `chatterbox-turbo` (alias `turbo`) | tts | `workers/tts/chatterbox` | GPU, ~3.3 GB. Larger Chatterbox (350M): better quality, ~1 s first audio. Same voices folder and tags as Nano. |
| `voxcpm2` (alias `vox`, `voxcpm`) | tts | `workers/tts/voxcpm` | GPU, ~7.4 GB, 48 kHz, `streaming: native`. Voice design via the `instructions` field, cloning from `voices/<name>.wav` (+ optional `<name>.txt` transcript), voice LoRAs from `voices/<name>.lora` (`tools/lora`). Uses `torch.compile` through triton-windows; loading takes ~75 s. |
| `voxcpm-0.5b` (alias `vox-0.5b`) | tts | `workers/tts/voxcpm` | The first VoxCPM (0.5B, English and Chinese) in the same worker (`VOXCPM_MODEL`): 16 kHz, upsampled by LavaSR, `streaming: native`. Cloning from the same `voices/<name>.wav` clips, only those with a `<name>.txt` transcript; no voice design or style tags. |
| `voxcpm1.5` (alias `vox-1.5`) | tts | `workers/tts/voxcpm` | VoxCPM 1.5 (0.8B), the same as `voxcpm-0.5b` but 44.1 kHz, so no LavaSR. |
| `zonos3-mini` (alias `zonos`, `zonos3`) | tts | `workers/tts/zonos3` | GPU, ~2.5 GB, 44.1 kHz, first audio ~60 ms. The worker runs Zyphra's C++ server (`repo/servers/ggml`, built by `build-cuda.cmd` against the CUDA 12.9 toolkit unpacked in `cuda/`; weights in `repo/servers/ggml/gguf`) and adapts it: style tags become steering controls, `speed` sets the speaking-rate condition. 10 English voices, cloning from `voices/<name>.wav`. CPU fallback. |
| `zonos3-mini-cpu` (alias `zonos-cpu`) | tts | `workers/tts/zonos3` | The same on the CPU (`build-cpu.cmd`): no VRAM, first audio ~0.7 s, ~1.6× real time. |
| `kokoro-clean`, `chatterbox-nano-clean` (`nano-clean`), `chatterbox-turbo-clean` (`turbo-clean`) | tts | variants | The base model's output upsampled to 48 kHz by LavaSR (~50 ms extra first audio). They share the base model's worker, so switching between e.g. `kokoro` and `kokoro-clean` never reloads. |

Slots: models in the same slot swap (one loaded at a time); each slot keeps its own model, so different slots stay loaded side by side. A speech model's `slot` defaults to its group (`stt`, `tts`). `/running` shows each slot as `<group>:<slot>`, and `/unload?category=stt` unloads all STT slots (`stt:qwen-asr` just that one).

Variants and post processors: a model with `base:` shares that model's worker and inherits its settings; `post:` names a processor from the config's `post:` section. Post processors (`workers/post/lavasr`, ~0.5 GB VRAM) stay loaded next to the current TTS model and take streamed PCM over `WS /process?rate=<input rate>`, answering with `{"type":"ready","sample_rate":...}`, processed PCM, then `{"type":"done"}` after the client's `end`.

LavaSR modes: plain `lavasr` upsamples input below 44.1 kHz and keeps the original band (48 kHz VoxCPM2 output passes
through); `lavasr:rebuild` takes any input down to 16 kHz and lets LavaSR rebuild everything above 8 kHz (a clean-up for
grainy output); `lavasr:denoise` also runs LavaSR's denoiser first. The speech endpoint, the TTS stream and conversations
take a `post` setting, and a model name may carry the mode as a suffix for clients that only send `model`:
`voxcpm2+lavasr`, `voxcpm2+rebuild`, `voxcpm2+denoise`, `voxcpm2+none`.

Unknown voice names (such as OpenAI's `alloy`) fall back to the model's default voice.
`instructions` (OpenAI's voice/style field) is passed to the worker; VoxCPM2 uses it as a voice description, the others ignore it.

## Setup

Memorize runs on Windows and Linux. Memorize's own venv is `.venv` (Python 3.10, `requirements.txt`); Qwen3-ASR's
worker uses it too. Each other worker has its own venv, made from the `requirements.txt` next to it (Python 3.10;
Zonos' adapter 3.12). `tools/setup.py` makes them all with [uv](https://docs.astral.sh/uv/) (and clones Zonos' repo):

```bash
python tools/setup.py              # every venv; or name some: kokoro zonos3. --fresh rebuilds, --dry-run prints
./serve.sh                         # serve.cmd on Windows
```

- **Per-machine paths** are macros, each with a `windows:` and a `linux:` value: the GGUF folder (`models`) and
  llama.cpp (`llama_cpp`, `llama_server`). `config.yaml` has defaults; set yours in `local.yaml`.
  `${python}` in a command is the worker's own venv Python on either system.
- **Linux workers** run in their own process group and get SIGKILL if Memorize dies; GPU memory comes from NVML
  (`nvidia-ml-py`). On Windows they're in a job object, and GPU memory comes from the performance counters.
- `workers/stt/moonshine/.env`: Moonshine's settings (see `workers/stt/moonshine/server.py`).
- Kokoro needs `espeak-ng` on Linux (`pacman -S espeak-ng`).
- ZONOS3-Mini: build its C++ server in `workers/tts/zonos3/repo` with `build-cuda.sh` / `build-cpu.sh`
  (`.cmd` on Windows).
- Voice clips for cloning go in `workers/tts/<model>/voices/` (not in git).

## Adding a model

Add an entry to `config.yaml` (speech), `llm.yaml` (LLMs) or `local.yaml` (decision, embeddings) and restart Memorize.
A TTS worker needs to provide `GET /health`, `GET /voices` and `POST /synthesize`. The request is `{"chunks": [...], "voice", "speed", "options"}` and the response is streamed int16 PCM with an `X-Sample-Rate` header.
With `streaming: native`, `chunks` holds the whole input as one string and the worker should send audio as it generates it.
Give a TTS model `voices` and/or `voicesDir` so voice queries don't have to load it.
To add another streaming type, add a name to `STREAMING_MODES` (`core.py`) and a text-splitting function to `CHUNKERS` (`speech.py`).
An STT worker needs to provide the same `/v1/audio/transcriptions` and `/v1/stream` as `workers/stt/moonshine/server.py`.
