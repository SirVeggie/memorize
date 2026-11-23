"""VoxCPM2 on ttf-home (github.com/oguzeldereli/ttf-home, a .ttf model, no PyTorch) for Memorize.

Starts `ttf-home MODEL --serve` (ttf-home.patch adds that server for speech models) as a child on a free local port and
puts Memorize's worker API in front of it:
  GET  /health      200 once the engine has loaded the model
  GET  /voices      {"voices": ["default", ...], "default": "default"}: the clips in the voxcpm worker's voices folder
  POST /synthesize  {"chunks": [...], "voice": "...", "instructions": "...", "options": {}}
                    -> raw mono int16 PCM, streamed patch by patch as the engine decodes it; rate in X-Sample-Rate

Cloning as the PyTorch worker (workers/tts/voxcpm) does it: a clip with a <name>.txt transcript is both the reference
and the audio the take continues from (the closest clone); without a transcript, or with the transcript setting off,
the clip is the reference only. A styled piece ([tag] or a voice description) uses the clip as reference only, since
VoxCPM2 reads a description only at the very start of its text. No LoRAs and no chaining of pieces.

Setup:
  cd ~/software/ttf-home && git apply <memorize>/workers/tts/voxcpm-ttf/ttf-home.patch
  cmake -S engine -B engine/build-cuda -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
  cmake --build engine/build-cuda -j --target ttf-home
and into ${models}/voxcpm2-ttf: ttf-VoxCPM2.ttf and ttf-VoxCPM2-vae-q8_0.ttf (the VAE is found next to the model).
"""
from __future__ import annotations

import atexit
import ctypes
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
ENGINE_BIN = os.path.expanduser(os.environ["VOXCPM_TTF_BIN"])   # ttf-home's engine/build-cuda/ttf-home
MODEL = os.path.expanduser(os.environ["VOXCPM_TTF_MODEL"])      # ttf-VoxCPM2.ttf
VOICES_DIR = Path(os.environ.get("VOXCPM_VOICES", HERE.parent / "voxcpm" / "voices"))
# See the voxcpm worker: silence after a continued clip makes the take start without the speaker's pause.
PROMPT_PAD = float(os.environ.get("VOXCPM_PROMPT_PAD", "2.5"))
PROMPT_PAD_SHARE = 0.15  # at most this share of the clip's length: see the voxcpm worker (a short clip went silent)


def prompt_pad(clip: Path) -> float:
    with wave.open(str(clip)) as w:
        return min(PROMPT_PAD, PROMPT_PAD_SHARE * w.getnframes() / w.getframerate())


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def die_with_parent() -> None:
    if sys.platform == "linux":  # the engine holds VRAM: never let it outlive this worker
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


started = time.monotonic()
ENGINE_PORT = free_port()
engine = subprocess.Popen([ENGINE_BIN, MODEL, "--serve", "--host", "127.0.0.1", "--port", str(ENGINE_PORT),
                           *os.environ.get("VOXCPM_TTF_ARGS", "").split()],
                          preexec_fn=die_with_parent if sys.platform == "linux" else None)
atexit.register(engine.terminate)
client = httpx.Client(base_url=f"http://127.0.0.1:{ENGINE_PORT}", timeout=httpx.Timeout(None, connect=5))

while True:  # the engine loads the model before it listens
    if engine.poll() is not None:
        sys.exit(f"[voxcpm-ttf] ttf-home exited with code {engine.returncode} while loading")
    try:
        SAMPLE_RATE = client.get("/health", timeout=2).json()["sample_rate"]
        break
    except (httpx.HTTPError, KeyError, ValueError):
        time.sleep(0.25)
lock = threading.Lock()  # the engine serves one request at a time


def voice_files() -> dict[str, Path]:
    return {p.stem: p for p in sorted(VOICES_DIR.glob("*.wav"))} if VOICES_DIR.exists() else {}


def transcript_of(path: Path) -> str | None:
    """The clip's transcript, if it ends a sentence (see the voxcpm worker for why)."""
    txt = path.with_suffix(".txt")
    if not txt.exists():
        return None
    text = txt.read_text(encoding="utf-8").strip()
    return text if text.rstrip("\"'”’)").endswith((".", "!", "?", "…")) else None


# The same tags as the voxcpm worker: [style] sets the delivery up to the next tag, [normal] goes back to the request's
# instructions, sound tags go to the model in its own spelling, pronunciation links [word](/ipa/) are left alone.
TAG = re.compile(r"\[([^\[\]()]{1,300})\](?!\()")
SOUNDS = {"laughing": "[laughing]", "laugh": "[laughing]", "sigh": "[sigh]", "uhm": "[Uhm]", "shh": "[Shh]"}


def styled_segments(text: str, base_style: str, tags: bool) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    style, pos, buf = base_style, 0, ""
    for m in TAG.finditer(text):
        name = " ".join(m.group(1).split())
        if name.lower() in SOUNDS:
            buf += text[pos:m.start()] + SOUNDS[name.lower()]
        elif not tags:
            buf += text[pos:m.end()]
        else:
            buf += text[pos:m.start()]
            if buf.strip():
                out.append((style, buf.strip()))
            buf, style = "", base_style if name.lower() == "normal" else name
        pos = m.end()
    buf += text[pos:]
    if buf.strip():
        out.append((style, buf.strip()))
    return out


def flag(options: dict, name: str, default: bool) -> bool:
    value = options.get(name, default)
    return value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")


def speak(text: str, clip: Path | None, transcript: str | None, options: dict):
    body = {"input": text, "cfg": float(options.get("cfg_value", 2.0)),
            "timesteps": int(options.get("inference_timesteps", 10)),
            "seed": int(options.get("seed", time.time_ns() % 2 ** 31))}
    if clip:
        body["ref_wav"] = str(clip)
        if transcript:
            body.update(prompt_wav=str(clip), prompt_text=transcript, prompt_pad=prompt_pad(clip))
    with client.stream("POST", "/v1/audio/speech", json=body) as r:
        if r.status_code != 200:
            raise RuntimeError(f"ttf-home: {r.read().decode(errors='replace')}")
        odd = b""  # int16 PCM in pieces of any length
        for data in r.iter_bytes():
            data = odd + data
            cut = len(data) & ~1
            data, odd = data[:cut], data[cut:]
            if data:
                yield data


def silence(seconds: float) -> bytes:
    return b"\0\0" * int(seconds * SAMPLE_RATE)


for _ in speak("Ready when you are.", None, None, {}):  # the first request builds the graphs
    pass
print(f"[voxcpm-ttf] loaded {Path(MODEL).name} in {time.monotonic() - started:.1f}s, {SAMPLE_RATE} Hz, "
      f"{len(voice_files())} cloned voices", flush=True)

def encode_voices() -> None:
    """Encode every clip ahead (as reference, and padded for continuation when it has a transcript), so a voice's
    first request starts as fast as the next. One clip at a time under the lock: a request waits for one at most."""
    for clip in voice_files().values():
        clips = [(clip, 0.0)] + ([(clip, prompt_pad(clip))] if transcript_of(clip) else [])
        for path, pad in clips:
            with lock:
                try:
                    client.post("/v1/audio/encode", json={"wav": str(path), "pad": pad}).raise_for_status()
                except httpx.HTTPError as e:
                    print(f"[voxcpm-ttf] {path.name}: {e}", flush=True)


threading.Thread(target=encode_voices, daemon=True).start()
app = FastAPI(title="VoxCPM2 ttf-home worker")


class SynthRequest(BaseModel):
    chunks: list[str]
    voice: str | None = None
    speed: float = 1.0  # not supported; ignored
    instructions: str | None = None
    options: dict = {}


@app.get("/health")
def health() -> dict:
    return {"status": "ok" if engine.poll() is None else "engine exited", "model": Path(MODEL).name,
            "sample_rate": SAMPLE_RATE}


@app.get("/voices")
def voices() -> dict:
    return {"voices": ["default", *voice_files()], "default": "default"}


@app.post("/synthesize")
def synthesize(req: SynthRequest) -> StreamingResponse:
    clip = voice_files().get(req.voice or "default")  # unknown names: the default (designed) voice
    transcript = transcript_of(clip) if clip and flag(req.options, "transcript", True) else None
    style = (req.instructions or "").strip().strip("()")
    segments = [s for chunk in req.chunks for s in styled_segments(chunk, style, flag(req.options, "tags", True))]
    after = str(req.options.get("after") or "").strip()

    def body():
        if after:  # the text spoken just before: leave a pause instead of rushing in
            yield silence(0.35 if after.endswith((".", "!", "?", "…")) else 0.15)
        with lock:
            for i, (seg_style, seg) in enumerate(segments):
                if i:
                    yield silence(0.2)
                if seg_style:  # a description must lead the whole text: the clip as reference only
                    yield from speak(f"({seg_style}){seg}", clip, None, req.options)
                else:
                    yield from speak(seg, clip, transcript, req.options)

    return StreamingResponse(body(), media_type="application/octet-stream", headers={"X-Sample-Rate": str(SAMPLE_RATE)})


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "1245")), log_level="warning")
