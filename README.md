# Audio server

A local speech-to-text and text-to-speech gateway in the style of llama-swap: one HTTP/WebSocket front door
(OpenAI-compatible where possible) that starts each model as its own worker process on demand, swaps models
per slot, unloads them when idle, and has a small web UI for status and control.

- `audio/`: the gateway (`gateway.py`), its model list (`config.yaml`), the web UI (`ui.html`), model guides, and
  the full documentation: **[audio/README.md](audio/README.md)**.
- `stt/`: speech-to-text workers (Moonshine on the CPU, Qwen3-ASR through llama.cpp's `llama-server`).
- `tts/`: text-to-speech workers (Kokoro, Chatterbox, VoxCPM2, ZONOS3-Mini).
- `post/`: audio post processors (LavaSR upsampling to 48 kHz).

Windows-only as written (job objects, `.cmd` launchers, Windows paths in `config.yaml`).

## Setup

Each worker has its own venv, made from the `requirements.txt` next to it (Python 3.10; Zonos' adapter 3.12):

```powershell
cd tts\kokoro
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The gateway's venv is `audio\.venv`; Qwen3-ASR's worker uses it too. Then:

- `audio\.env`: `AUDIO_API_KEY=<a key of your choice>` (clients send it as `Authorization: Bearer ...`).
- `stt\moonshine\.env`: Moonshine's settings (see `stt/moonshine/server.py`).
- Qwen3-ASR: a llama.cpp release with `llama-server.exe` and the GGUF model and mmproj; set their paths in the
  `qwen-asr-0.6b` entry of `audio/config.yaml`.
- ZONOS3-Mini: clone https://github.com/Zyphra/ZONOS3-Mini into `tts/zonos3/repo` and build its C++ server
  with `tts\zonos3\build-cuda.cmd` (or `build-cpu.cmd`); see the comments in those scripts.
- Voice clips for cloning go in `tts/<model>/voices/` (not in git).

Start the gateway with `audio\serve.cmd`; it listens on port 1236 (`listen` in `config.yaml`).
