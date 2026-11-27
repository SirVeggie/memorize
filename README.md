# Memorize

Memorize manages your GPU's memory. It hosts any software that needs VRAM — speech to text, text to speech, LLMs,
decision models, embedding servers, or other programs — as workers it starts on demand, and decides what may hold
the card at the same time, so loading too much never grinds the machine to a halt.

Before anything loads, it checks the VRAM budget and makes room by evicting idle or lower-priority workers; idle ones
unload on their own. Programs outside Memorize (a game, a streaming host) can reserve VRAM too, and get it back from
whatever they outrank. The AI models it hosts sit behind a single OpenAI-compatible API.

- **One port, one API**: `/v1/chat/completions`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/embeddings`,
  as OpenAI clients expect, plus streaming WebSockets for live transcription and text-to-speech.
- **Speech models included**: Moonshine and Qwen3-ASR (STT); Kokoro, VoxCPM2 and ZONOS3-Mini (TTS), with
  voice cloning, voice design and LavaSR upsampling.
- **Your own LLMs** through llama.cpp's `llama-server`, configured like llama-swap, several loaded side by side when
  they fit.
- **Voice conversations**: a WebSocket that takes a microphone stream and answers with speech (STT → LLM → TTS), with
  speculation, fillers and barge-in for quick replies.
- **Web UI**: memory use, loaded models, per-model stats, API keys with per-model access, and recent activity.
- Runs on Windows and Linux, with an NVIDIA GPU (most models also have a CPU variant).

![Overview: GPU and system memory, VRAM budget, loaded models and sets](docs/screenshots/overview.png)

<details>
<summary>More screenshots: Models, API keys, Activity</summary>

**Models**: every model with its state, memory and stats; load or unload by hand.

![Models tab](docs/screenshots/models.png)

**API keys**: what each key may use, and its usage.

![API keys tab](docs/screenshots/keys.png)

**Activity**: recent requests and scheduler decisions.

![Activity tab](docs/screenshots/activity.png)

</details>

## Quick start

You need [uv](https://docs.astral.sh/uv/) (it fetches the right Python versions) and, for the GPU models, an NVIDIA
GPU with a recent driver.

```bash
git clone <this repo> memorize && cd memorize
python tools/setup.py            # makes every venv; or only some: python tools/setup.py kokoro moonshine
./serve.sh                       # serve.cmd on Windows
```

1. Open <http://localhost:6366/ui> on the same machine and set a password (the first one can only be set locally).
2. On **API keys**, create a key. It's shown once.
3. Try it:

```bash
curl http://localhost:6366/v1/audio/speech -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model": "kokoro", "input": "Hello from Memorize.", "voice": "af_heart"}' -o hello.mp3

curl http://localhost:6366/v1/audio/transcriptions -H "Authorization: Bearer $KEY" \
  -F file=@hello.mp3 -F model=moonshine
```

Moonshine and Kokoro download their weights on first use. A few speech models need one more step:

- **VoxCPM2** loads offline: download it once with `huggingface-cli download openbmb/VoxCPM2` (or set
  `VOXCPM_OFFLINE: "0"` in its `env` in `config.yaml`).
- **Qwen3-ASR** runs on llama.cpp: set `llama_cpp` in `local.yaml` and put its GGUF files in `<models>/asr`.
- **ZONOS3-Mini** needs its C++ server built: `workers/tts/zonos3/build-cuda.sh` (`.cmd` on Windows).

LLMs, decision models and embedding servers are yours to add (below).

## Configuration

| File | In git | What it holds |
|---|---|---|
| `config.yaml` | yes | The speech models, the memory budget, model sets, the port. |
| `llm.yaml` | no | Your LLMs. Start from [`llm.example.yaml`](llm.example.yaml), or convert a llama-swap config with `tools/import_llama_swap.py`. |
| `local.yaml` | no | This machine's paths, decision and embedding models, extra sets, the conversation LLM. Overrides `config.yaml`. Start from [`local.example.yaml`](local.example.yaml). |

```bash
cp llm.example.yaml llm.yaml
cp local.example.yaml local.yaml   # then set your paths and models
```

A typical `local.yaml` only needs to say where your models are:

```yaml
macros:
  models: {windows: D:/gguf, linux: ~/gguf}             # your GGUF files
  llama_cpp: {windows: C:/tools/llama.cpp, linux: ~/llama.cpp}

converse:
  llm: qwen3-8b-voice                                    # the LLM for voice conversations
```

and an LLM in `llm.yaml` is a `llama-server` command line:

```yaml
llm:
  models:
    qwen3-8b:
      description: Qwen3 8B · 32k context
      cmd: ${llama_server} -m ${models}/qwen/Qwen3-8B-Q4_K_M.gguf --port ${PORT} -c 32768 -ngl 999
```

Memorize picks up a changed config file by itself, within a couple of seconds ([details](docs/configuration.md#config-changes)). Voice clips for cloning go in `workers/tts/<model>/voices/<name>.wav`
and are used as `"voice": "<name>"`.

## Using it from code

Any OpenAI client works. Point it at `http://localhost:6366/v1` with your Memorize key:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:6366/v1", api_key="sk-mem-...")

reply = client.chat.completions.create(model="qwen3-8b", messages=[{"role": "user", "content": "Hi!"}])
print(reply.choices[0].message.content)

with client.audio.speech.with_streaming_response.create(model="kokoro", voice="af_heart",
                                                        input="Streaming speech.") as audio:
    audio.stream_to_file("speech.mp3")
```

`GET /v1/models` lists what your key may use. Each speech model also serves a short guide on what it supports:
`GET /tts/v1/models/voxcpm2`.

## More

- [API reference](docs/api.md): every endpoint, keys and admin API, TTS streaming, voice conversations.
- [Configuration](docs/configuration.md): memory scheduling and sets, the speech models, keep-warm, adding a model.
- [Voice LoRAs](tools/lora/README.md): train a VoxCPM2 voice from someone's recorded lines.

## License

MIT, see [LICENSE](LICENSE). `tools/lora/vendor/train_voxcpm_finetune.py` comes from VoxCPM and stays under the
Apache License 2.0. The models themselves have their own licenses.
