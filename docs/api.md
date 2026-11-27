# API reference

Everything is on one port (6366 by default, `listen` in `config.yaml`). Clients send an API key made in the web UI.

## One base per type, or `/v1` for all

Like OpenAI's API, `/v1` tells the kinds apart by the path: `/v1/chat/completions` (and every other LLM
path) goes to the LLMs, `/v1/systemone` to the decision models, `/v1/embeddings` to the embedding server, `/v1/audio/transcriptions` to STT and
`/v1/audio/speech` and `/v1/audio/voices` to TTS. The streaming WebSockets are `/v1/audio/transcriptions/stream` and
`/v1/audio/speech/stream`. `GET /v1/models` lists every model the key may use, each with a `type` (`llm`, `decision`,
`embed`, `stt`, `tts`; not an OpenAI field), and `?type=stt,tts` narrows it. A request that names a model goes to that
model's group whatever the path, so clients that reached a decision model as an LLM keep working.

Clients that fill a model menu from `/v1/models` (Open WebUI, say) would show every kind there, so give such a client
a per-type base (`/llm/v1`, `/tts/v1`, ...), whose lists hold only that type (also with `type`), or a key that may only
use that type: every model list holds only what the key may use. An LLM's own embeddings (llama-server's
`/v1/embeddings`) are at `/llm/v1/embeddings`; `/v1/embeddings` is the embedding server's.

## Keys and admin API

Clients send a key as `Authorization: Bearer <key>` (or `X-Api-Key`; WebSockets can use `?token=`). Keys are stored
hashed in `state/keys.json`. A key without access to a group or model gets 403; no key or an unknown one, 401.
Browser pages on other origins (Scribe pages) can call the API with a key when their origin is in `cors` in
`config.yaml` (cookies are never sent cross-origin, so they still need the key).
The logged-in web UI needs no key: its session (the `X-Memorize-Session` header, or `?session=` on a WebSocket) may use
every model, which is how the talk page works.

Admin API: the web UI's session may do everything; a key needs the admin level for the area. "Included" means the
models the key may use (post processors count with any TTS access).

| Area | Levels | Allows |
|---|---|---|
| `stats` | none / included / all | `GET /admin/status`, `GET /running`. With included: only those models, their requests (other keys' names hidden), decisions and sets. |
| `models` | none / included / all | `POST /admin/load {"model", "ttl", "force"}` (in the background through the scheduler; `ttl` in seconds, 0 = never; `force`: without evicting anything, past the ceiling), `POST /admin/unload {"model"}`, `POST /admin/ttl {"model", "ttl"}` (a model's idle timer, kept across unloads and restarts in state/timers.json; `ttl` null = the configured one; on a loaded model it applies at once), `POST /unload`. `POST /admin/sets {"name", "active"}` and `POST /admin/config/reload` (load the config again now; returns `error` and the `restart` settings) need all. |
| `keys` | none / read / write | read: `GET /admin/keys`, `DELETE /admin/keys/{id}`. write: also `POST /admin/keys {"name", "access", "admin"}`, `POST /admin/keys/{id}` (changes, or `"reset_stats": true`) and changing the password. |
| `vram` | none / low / high / max | The highest priority its VRAM reservations may have (below). |

`access` maps groups to model lists: `{"llm": ["*"], "tts": ["kokoro"]}`; `admin` maps areas to levels:
`{"stats": "included", "models": "none", "keys": "read"}` (`true` = all of it). A key can only give out what it has
itself: a key it creates or changes gets no models and no admin levels beyond its own, and it can't change or delete a
key that has more access than it does. The web UI can do anything.

### VRAM reservations

For programs on this machine (called directly, not through a proxy) that need room on the card; how they're
scheduled is in [configuration](configuration.md#vram-reservations).

```json
POST /admin/vram/reserve
{"name": "sunshine", "priority": "max", "pid": 1234, "usage": {"process": "sunshine"},
 "dynamic": {"initial_gb": 1.5, "headroom_gb": 0.3},
 "release": {"drop": true}, "kill": {"command": ["/path/to/memorize/tools/sunshine-restart.sh"]}, "grace_s": 5}
```

- The size: `gb` (fixed), or `dynamic` (the program's use plus `headroom_gb`; at least `initial_gb` in all until its
  VRAM has grown and held level for `settle_s`, default 10, or for `initial_s`, default 120).
- `usage`: how to measure the program's VRAM. `{"pids": [..]}` (with their children), `{"process": "name"}`, or
  `{"url": "http://127.0.0.1:…"}` (a GET answering `{"vram": bytes}` or `{"vram_gb"}`, read every few seconds).
  Default: `pid` and its children. A dynamic reservation needs one of them.

- `priority`: `low`, `high` or `max`, at most the key's `vram` level (the default).
- `pid`: the program using the room. Optional; with it the room shrinks as it grows on the card, and the reservation
  ends when it exits.
- `release` (graceful) and `kill` (forced), how Memorize takes it back, required below `max`: `{"url": "http://127.0.0.1:…"}`
  (a POST with `{"name", "action", "reason"}`), `{"command": ["prog", "arg"]}`, `{"signal": "TERM"}` (to `pid`), or,
  for release only, `{"drop": true}`. A release is done when the reservation is lifted, the program exits or gives back
  what it took; otherwise `kill` follows after `grace_s` (default 15, at most 120).
- The same `name` replaces the reservation; `"gb": 0` lifts it. 409 when that much can't be freed at that priority.

`POST /admin/vram/resize {"name", ...}` asks for more or gives some back, keeping the reservation (re-reserving under
the same name starts it over): `gb` or `add_gb` (negative to give back) for a fixed one, `headroom_gb` or
`initial_gb` (which starts the initial phase again) for a dynamic one. More is admitted at its priority like a new
reservation, or refused with 409 leaving it as it was; less is freed at once.

`POST /admin/vram/release {"name", "force"}` takes one back (force: straight to kill). Reservations show in
`GET /admin/status` under `scheduler.reservations` (`size`, `used`, `room`, `starting`), their room as
`scheduler.budget.reserved`, and, with stats "all", every other program on the card in `scheduler.budget.processes`.

## LLMs (`/llm/v1`)

Endpoints: everything llama-server offers (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`,
`/completion`, `/apply-template`, `/tokenize`, ...). The model comes from the JSON body's `model`, a form field,
`?model=`, or the path `/upstream/<model>/<path>` (llama-swap's direct route). Without one, the loaded LLM is used if
exactly one is loaded, else `llm.default`. Also: `GET /v1/models` (the models the key may use, with `loaded`
and `type`),
`GET /running` and `GET /unload` (llama-swap's), `GET /health`. Token counts and speed come from each answer's
`usage` and `timings` (streamed or not) and show in the web UI, per model and per key.

## Decision models (`/decision/v1`)

Decision models (`decision:` in `local.yaml`) emulate TypeSafe's Jev: instead of writing text, they answer typed
questions about a `state` (`noul`: a yes probability; `choice`: one of named options with probabilities; `score`: a
level on an ordered scale) in one non-streamed request to `/decision/v1/systemone`. Memorize passes the request to the
model's own llama-server build, which implements the API. Keys get access to them as their own group.

## Embeddings (`/embed/v1`)

An embedding server (`embed:` in `local.yaml`) runs as a worker, e.g. on the GPU with a CPU `fallback` for when
there's no room, or on the CPU with its GPU copy as `burst` for big batches (see configuration.md). Every path goes through to it: OpenAI's `POST /v1/embeddings` (text), its own `POST /embed` (text and images) and llama.cpp's `POST /embedding`
(so `/embed/v1/embeddings`, `/embed/embed`, `/embed/embedding`, as far as the server has them). `GET /v1/models` lists the
embedding models. `/health` answers without loading it. Memorize checks the client's key, so the worker can run without one.

## Speech endpoints (`/stt/v1`, `/tts/v1`)

Each is under `/v1` too (see the top of this page).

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

Picking a model: the `model` field (form, JSON, or `?model=` on the WebSocket). A missing or unknown name uses the
loaded model, else the group's default. Each response names the model that answered in `X-Model`.

TTS streaming: `"stream": true` sends audio while it is being made. How depends on the model's `streaming` setting, which `/tts/v1/models` also reports:
- `sentence`: the model can't stream by itself. Memorize splits the text into sentences, with a short first chunk, and sends each one as soon as it is done. Kokoro.
- `native`: the model streams audio mid-sentence by itself, so it gets the whole text in one piece. VoxCPM2.
`pcm` is raw 16-bit mono; its rate is in `X-Sample-Rate` (24000 for Kokoro, 44100 for ZONOS3-Mini, 48000 for VoxCPM2 and the `-clean` variants).
Tags: `/tts/v1/models` lists each model's `tags`. A style tag like `[whispering]` stays on for the rest of the input, because Memorize repeats it on every following chunk. Another style tag replaces it, and `[normal]` turns it off (`[normal]` is removed before the text reaches the model). Sound tags like `[laugh]` are one-off and not repeated.
Extra JSON fields go to the worker as options. VoxCPM2, for example, takes the settings its `settings` schema lists.

### Model settings

Every speech model publishes what a client may set besides the text and voice as `settings` in its model info: a
JSON Schema object whose properties are request fields (`speed`, `instructions`, model options; for STT the upload's
form fields and the stream's query parameters), from `settings:` in `config.yaml`. Memorize checks every request
against it (`server/settings.py`): values are converted where unambiguous (`"0.7"` → 0.7), and an out-of-range or
unknown setting is a 400 naming it (header `X-Memorize-Setting`; `"setting"` in a stream's error message). Standard
OpenAI fields a model doesn't take (`language` on Moonshine, for example) are ignored, as before.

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
- **Keep-warm** holds the GPU clocks up for the whole conversation ([configuration](configuration.md#keep-warm)).

Settings, as query parameters (`?token=...&voice=myvoice&end_ms=500`) or `{"type":"config", ...}`: `stt`, `llm`,
`tts`, `voice`, `speed`, `instructions` (the TTS voice description), `post` (a post processor for the voice: `lavasr`,
`lavasr:rebuild`, `lavasr:denoise`; `none` for none; default: the model's own), `tts_options`, `stt_options`, `llm_options`
(objects; as JSON text in a query), `system` (the LLM's instructions), `expressive`, `language` (a hint for the STT
model, e.g. `en`; empty detects it), `rate` (the microphone's sample rate, default 16000), `out_rate` (the audio sent
back, default 24000), `vad_db` (10), `gate` (true), `gate_db` (18), `speech_db` (see above), `end_ms` (600), `end_ms_long`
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
