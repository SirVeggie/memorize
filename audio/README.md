# Audio gateway

One server for speech-to-text and text-to-speech at `memorize.example.com` (Caddy -> `localhost:1236`), which also
decides what may use the GPU on this machine: the LLMs (in front of llama-swap), embeddings and the audio models.
It works like llama-swap. `config.yaml` lists the models, and each one runs as its own worker process in its own venv.
Models load on their first request (nothing is preloaded, so the VRAM stays free until then) and unload after 2 hours idle (`ttl` in `config.yaml`; a model can set its own).
Each slot holds one model; a request for another model in the same slot stops the current one and starts the new one (see Slots below).

Web UI: `http://localhost:1236/ui` (or `https://memorize.example.com/ui`). It asks for the API key once and shows the loaded models with their VRAM and RAM, GPU and system memory, idle timers, per-model stats (requests, errors, time to first audio, real-time factor) and the last requests. Models can be loaded with a custom idle timer, unloaded, or given a new timer.
If a request fails because a worker broke (it lost the GPU after a driver reset, or stopped answering), the worker is marked and the next request restarts it.

Keeper template: `audio` (the old `moonshine` template is kept for rollback, with autoStart off).

## Memory scheduling

Before any model loads (an audio worker, an LLM, the embedding server), `scheduler.py` checks that its footprint fits
under the VRAM ceiling (`budget` in `config.yaml`, 19.5 GB: past that, Windows starts paging GPU memory). If it doesn't:

1. Loaded models are evicted: idle ones first, then models of lower-priority **sets**, longest idle and quickest to
   reload first. Models with requests in flight, or in a **live** set, are never evicted.
2. If that isn't enough, the set's `on_full` decides: `fallback` (the model's `fallback`, e.g. `zonos3-mini-cpu`,
   `sv-embed-cpu`, `moonshine-medium` for `qwen-asr-0.6b`), `wait` (up to `wait_s`), or `refuse` (503 with `Retry-After`).

Sets (`sets:` in `config.yaml`) group models that work together, with a priority: realtime-voice (90) >
large-llm (70) > image-processing (50); models in no set get 30. A set is:
- `live` while speech runs: a stream open on one of its `live` models, or a request to one in the last 60 s. A live
  set's models are protected, so for example a large LLM is refused during a conversation.
- `active` when any member was used in the last 5 minutes: only a higher priority may evict its models.
- `pinned` from the web UI (Pin / Release): active until released, and its models load right away.
- `idle` otherwise: its models are the first to go.

`warm` lists models whose requests load the rest of the set in the background, into free or idle room only
(speech input warms realtime-voice's LLM and TTS). A set may raise its own `vram_ceiling_gb` (large-llm: 23 GB,
since one big model alone on the card runs fine; the 19.5 GB limit is about many processes sharing it).

Footprints are learned: the peak VRAM and private RAM each model used while loaded, saved in `state/footprints.json`.
Until a model has been measured, `footprints:` in `config.yaml` or, for llama-swap models, the size of its GGUF files plus
its context is assumed. The web UI shows the budget, the sets, llama-swap's model and every decision the scheduler made.
When something outside the gateway (a game) pushes the card past the ceiling, idle models are unloaded.

## Fronts

The gateway also answers on the ports of the servers it manages, so clients keep their URLs (`fronts:` in `config.yaml`):

| Port | Front | What happens |
|---|---|---|
| 1234 | `llm` | llama-swap's old port (`llm.example.com`). Requests for the gateway's own LLM workers (`llm:` in `config.yaml`, now `h2o-lightning-4b`) go to them; the rest go to llama-swap, which moved to `127.0.0.1:1233`, after the scheduler made room for the requested model (or refused it). `/v1/models` lists both. The key is llama-swap's (`apiKeys` in its config), checked before anything loads. |
| 8100 | `embed` | sv-embed (`embed.example.com`), run as a worker: `sv-embed` on the GPU, or `sv-embed-cpu` when there's no room. `/health` answers without loading it. Its own key (`EMBED_API_KEY` in its `.env`) is checked before anything loads. |

llama-swap keeps working as before behind the front (its UI, `/upstream`, `/running`), but its port is internal now;
the Keeper templates were updated (llama-swap: health on 1233; sv-embed: autostart off, since the gateway runs it).

## Endpoints

Auth: `Authorization: Bearer <AUDIO_API_KEY>` from `.env`. WebSockets can pass `?token=` instead.

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | No auth. Shows the loaded model per category. |
| GET | `/running` | Loaded workers, ports, idle time. |
| POST | `/unload` | Stops workers. `?category=stt` or `tts` stops just one. |
| GET | `/ui` | The web UI (the page itself needs no key; its data calls do). `/` redirects here. |
| GET | `/admin/status` | Everything the UI shows: system memory and GPU, every model's state, VRAM, RAM, timer and stats, recent requests. |
| POST | `/admin/load` | `{"model", "ttl"}`: start loading a model in the background; `ttl` (seconds, 0 = never) overrides its idle timer for this load. |
| POST | `/admin/unload` | `{"model"}`: unload the worker serving that model. |
| POST | `/admin/ttl` | `{"model", "ttl"}`: change a loaded model's idle timer, counted from now (`null` = back to the configured one). |
| GET | `/stt/v1/models`, `/tts/v1/models` | Configured models, with `features`, `streaming` and `tags`. |
| GET | `/stt/v1/models/{id}`, `/tts/v1/models/{id}` | One model (id or alias), plus `guide`: Markdown on what it supports and how to use it. Guides live in `guides/`. |
| POST | `/stt/v1/audio/transcriptions` | OpenAI multipart (`file`, `model`, `response_format`). |
| WS | `/stt/v1/stream?rate=16000&model=...` | PCM16 mono frames in, `partial` / `final` JSON out. Send `stop` to flush. |
| GET | `/tts/v1/audio/voices?model=...` | `{"voices": [...], "default": "..."}` from `config.yaml`. Doesn't load the model. Unknown model is a 404; no model means the loaded one. |
| POST | `/tts/v1/audio/speech` | OpenAI JSON: `model`, `input`, `voice`, `response_format` (mp3, opus, aac, flac, wav, pcm), `speed`, `stream`. |
| WS | `/tts/v1/stream?model=...&response_format=...` | Text in as it arrives (LLM tokens), audio out while text is still coming. See below. |

Picking a model: the `model` field (form, JSON, or `?model=` on the WebSocket). A missing or unknown name uses the loaded model, else the category default.
Each response names the model that answered in `X-Model`.

TTS streaming: `"stream": true` sends audio while it is being made. How depends on the model's `streaming` setting, which `/tts/v1/models` also reports:
- `sentence`: the model can't stream by itself. The gateway splits the text into sentences, with a short first chunk, and sends each one as soon as it is done. Kokoro and Chatterbox.
- `native`: the model streams audio mid-sentence by itself, so the gateway passes it the whole text in one piece. VoxCPM2.
`pcm` is raw 16-bit mono; its rate is in `X-Sample-Rate` (24000 for Kokoro and Chatterbox, 44100 for ZONOS3-Mini, 48000 for VoxCPM2 and the `-clean` variants).
Tags (Chatterbox): `/tts/v1/models` lists each model's `tags`. A style tag like `[whispering]` stays on for the rest of the input, because the gateway repeats it on every following chunk. Another style tag replaces it, and `[normal]` turns it off (`[normal]` is removed before the text reaches the model). Sound tags like `[laugh]` are one-off and not repeated.
Extra JSON fields go to the worker as options. Chatterbox, for example, takes `temperature`, `top_p`, `top_k` and `repetition_penalty`.

```bash
curl https://memorize.example.com/tts/v1/audio/speech -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"kokoro","input":"Hello there.","voice":"af_heart","response_format":"mp3","stream":true}' -o hi.mp3
```

### TTS input streaming (`WS /tts/v1/stream`)

For LLM replies: send tokens as they arrive and get audio back before the reply is finished. The gateway decides where to cut the text. It waits for a sentence end (punctuation plus a space, or a line break, but not "St." or "3.5"), keeps the first chunk short, and packs later sentences into larger chunks (100 → 150 → 225 → 300 characters) for smoother speech. It does this for every model, `native` ones included, since no model takes text mid-generation. One connection carries any number of turns (replies), played in order; each turn is its own audio stream.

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

Audio is sent faster than real time, so a client should buffer it and, on cancel, also drop what it has buffered. A bad key closes the handshake with HTTP 403.

## Models

| Name | Category | Where | Notes |
|---|---|---|---|
| `moonshine-medium` (default, alias `moonshine`, `whisper-1`) | stt | `stt/moonshine` | CPU. |
| `moonshine-small` | stt | `stt/moonshine` | Lighter CPU model. |
| `qwen-asr-0.6b` (alias `qwen-asr`) | stt | `stt/qwen-asr` | GPU, ~2.6 GB. Qwen3-ASR through llama.cpp's llama-server (started by the worker; model files in `C:\llm-models\asr`). More accurate than Moonshine and multilingual; whole recordings only, no live stream. Own slot `qwen-asr`, so it stays loaded next to Moonshine. Preloaded. |
| `kokoro` (default, alias `tts-1`) | tts | `tts/kokoro` | GPU. 28 English voices (`af_heart`, `am_michael`, `bf_emma`, ...; `a`/`b` = US/UK, `f`/`m` = female/male). `a,b` blends voices. |
| `kokoro-cpu` | tts | `tts/kokoro` | Same model on CPU. |
| `chatterbox-nano` (alias `nano`) | tts | `tts/chatterbox` | GPU. Voice `default`, or any `tts/chatterbox/voices/<name>.wav` (5-10 s clean clip). Supports `[laugh]`, `[sigh]`, `[chuckle]`. |
| `chatterbox-turbo` (alias `turbo`) | tts | `tts/chatterbox` | GPU, ~3.3 GB. Larger Chatterbox (350M): better quality, ~1 s first audio. Same voices folder and tags as Nano. |
| `voxcpm2` (alias `vox`, `voxcpm`) | tts | `tts/voxcpm` | GPU, ~7.4 GB, 48 kHz, `streaming: native`. Voice design via the `instructions` field, cloning from `tts/voxcpm/voices/<name>.wav` (+ optional `<name>.txt` transcript). Uses `torch.compile` through triton-windows; loading takes ~75 s. |
| `zonos3-mini` (alias `zonos`, `zonos3`) | tts | `tts/zonos3` | GPU, ~2.5 GB, 44.1 kHz, first audio ~60 ms. The worker runs Zyphra's C++ server (`repo/servers/ggml`, built by `build-cuda.cmd` against the CUDA 12.9 toolkit unpacked in `tts/zonos3/cuda`; weights in `repo/servers/ggml/gguf`) and adapts it: style tags become steering controls, `speed` sets the speaking-rate condition. 10 English voices, cloning from `tts/zonos3/voices/<name>.wav`. Loading takes ~4 s. |
| `zonos3-mini-cpu` (alias `zonos-cpu`) | tts | `tts/zonos3` | The same on the CPU (`build-cpu.cmd`): no VRAM, first audio ~0.7 s, ~1.6× real time, loading ~12 s. |
| `kokoro-clean`, `chatterbox-nano-clean` (`nano-clean`), `chatterbox-turbo-clean` (`turbo-clean`) | tts | variants | The base model's output upsampled to 48 kHz by LavaSR (~50 ms extra first audio). They share the base model's worker, so switching between e.g. `kokoro` and `kokoro-clean` never reloads. |

Slots: models in the same slot swap (one loaded at a time); each slot keeps its own model, so different slots stay loaded side by side. A model's `slot` defaults to its category (`stt`, `tts`). `/health` lists every loaded model under `loaded`, `/running` shows each slot as `<category>:<slot>`, and `/unload?category=stt` unloads all STT slots (`stt:qwen-asr` just that one). A request without a known model goes to the default model's slot.

Variants and post processors: a model with `base:` shares that model's worker and inherits its settings; `post:` names a processor from the config's `post:` section. Post processors (`post/lavasr`, ~0.5 GB VRAM) stay loaded next to the current TTS model and take streamed PCM over `WS /process?rate=<input rate>`, answering with `{"type":"ready","sample_rate":...}`, processed PCM, then `{"type":"done"}` after the client's `end`. `/running` lists them as `post:<name>`.

Unknown voice names (such as OpenAI's `alloy`) fall back to the model's default voice.
`instructions` (OpenAI's voice/style field) is passed to the worker; VoxCPM2 uses it as a voice description, the others ignore it.

## Adding a model

Add an entry under `stt.models` or `tts.models` in `config.yaml` and restart the gateway.
A TTS worker needs to provide `GET /health`, `GET /voices` and `POST /synthesize`. The request is `{"chunks": [...], "voice", "speed", "options"}` and the response is streamed int16 PCM with an `X-Sample-Rate` header.
With `streaming: native`, `chunks` holds the whole input as one string and the worker should send audio as it generates it.
Give a TTS model `voices` and/or `voicesDir` in `config.yaml` so voice queries don't have to load it.
To add another streaming type, add a name to `STREAMING_MODES` and a text-splitting function to `CHUNKERS` in `gateway.py`.
An STT worker needs to provide the same `/v1/audio/transcriptions` and `/v1/stream` as `stt/moonshine/server.py`.
