"""VoxCPM2 through llama.cpp-omni (GGUF, no PyTorch) for Memorize.

Starts llama.cpp-omni's llama-tts-server as a child on a free local port and puts Memorize's worker API in front of it:
  GET  /health      200 once the engine has loaded the model
  GET  /voices      {"voices": ["default", ...], "default": "default"}: the clips in the voxcpm worker's voices folder
  POST /synthesize  {"chunks": [...], "voice": "...", "instructions": "...", "options": {}}
                    -> raw mono int16 PCM, streamed as the engine decodes it; rate in X-Sample-Rate

Cloning as the PyTorch worker (workers/tts/voxcpm) does it: a clip with a <name>.txt transcript is the audio the take
continues from; without a transcript, or with the transcript setting off, the clip is the reference only. A styled
piece ([tag] or a voice description) uses the clip as reference only, since VoxCPM2 reads a description only at the
very start of its text. Unlike that worker: no silence trim or stall cut-off after the voice has started.

Chaining (option chain, default on), as the voxcpm worker's default: each piece of a request continues from the
previous one (its audio and text after the clip's), so the voice and intonation carry on; a styled piece gets the
previous one as more reference audio instead. The engine keeps the last take for this.

Voice LoRAs: voices/<name>.lora folders (tools/lora; lora_config.json + lora_weights.safetensors), picked with the
lora option at lora_scale strength, with any voice. The engine runs the base LM's part as a llama.cpp adapter and adds
the rest into the acoustic model's F16 weights; switching LoRAs or strength takes a moment on the next piece.

Setup (next to the llama.cpp checkout; config.yaml's llama_cpp_omni macro):
  git clone https://github.com/tc-mb/llama.cpp-omni && cd llama.cpp-omni
  git apply <memorize>/workers/tts/voxcpm-gguf/llama.cpp-omni.patch   # VOXCPM2_MAX_CTX, clips by path and cached, anti-aliased resampling,
                                                                       # one take at a time, a closed stream stops its take,
                                                                       # chaining (prev / prev_ref) and voice LoRAs
  cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
  cmake --build build -j --target llama-tts-server
and into ${models}/voxcpm2-gguf: VoxCPM2-Acoustic-F16.gguf and VoxCPM2-BaseLM-Q8_0.gguf from DennisHuang648/VoxCPM2-GGUF.
"""
from __future__ import annotations

import array
import atexit
import contextlib
import ctypes
import json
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

import anyio
import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
SERVER = os.path.expanduser(os.environ["VOXCPM_GGUF_SERVER"])        # llama.cpp-omni's build/bin/llama-tts-server
BASE_LM = os.path.expanduser(os.environ["VOXCPM_GGUF_BASE_LM"])      # VoxCPM2-BaseLM-*.gguf
ACOUSTIC = os.path.expanduser(os.environ["VOXCPM_GGUF_ACOUSTIC"])    # VoxCPM2-Acoustic-*.gguf
VOICES_DIR = Path(os.environ.get("VOXCPM_VOICES", HERE.parent / "voxcpm" / "voices"))
# See the voxcpm worker: silence after a continued clip makes the take start without the speaker's pause.
PROMPT_PAD = float(os.environ.get("VOXCPM_PROMPT_PAD", "2.5"))
PROMPT_PAD_SHARE = 0.15  # at most this share of the clip's length: see the voxcpm worker (a short clip went silent)
# A take still silent after MAX_LEAD seconds went on with the padded clip's silence instead of speaking, and runs to the
# step limit (32 s) without a word: see speak_voiced.
MAX_LEAD = 3.0
LOUD = int(32768 * 10 ** (-45 / 20))  # a sample above -45 dBFS: the voice has started


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def die_with_parent() -> None:
    if sys.platform == "linux":  # the engine holds VRAM: never let it outlive this worker
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


started = time.monotonic()
ENGINE_PORT = free_port()
engine = subprocess.Popen([SERVER, "--host", "127.0.0.1", "--port", str(ENGINE_PORT),
                           "--voxcpm2-base-lm", BASE_LM, "--voxcpm2-acoustic", ACOUSTIC,
                           *os.environ.get("VOXCPM_GGUF_ARGS", "").split()],
                          preexec_fn=die_with_parent if sys.platform == "linux" else None)
atexit.register(engine.terminate)
ENGINE = f"http://127.0.0.1:{ENGINE_PORT}"
client = httpx.Client(base_url=ENGINE, timeout=httpx.Timeout(None, connect=5))

while True:  # the engine loads the model before it listens
    if engine.poll() is not None:
        sys.exit(f"[voxcpm-gguf] llama-tts-server exited with code {engine.returncode} while loading")
    try:
        models = client.get("/v1/audio/speech/models", timeout=2).json()["data"]
        break
    except (httpx.HTTPError, KeyError, ValueError):
        time.sleep(0.25)
SAMPLE_RATE = models[0]["sample_rate"]
lock = threading.Lock()  # requests in order (the engine only runs one at a time; a waiting one could go first)


def lora_dirs() -> dict[str, Path]:
    return {p.stem: p for p in sorted(VOICES_DIR.glob("*.lora")) if (p / "lora_weights.safetensors").exists()} \
        if VOICES_DIR.exists() else {}


def lora_args(options: dict) -> dict:
    """The engine's lora / lora_scale for a request: alpha / r times the strength ("" = none)."""
    path = lora_dirs().get(str(options.get("lora") or ""))
    if path is None:
        return {"lora": ""}
    cfg = json.loads((path / "lora_config.json").read_text(encoding="utf-8")).get("lora_config", {}) \
        if (path / "lora_config.json").exists() else {}
    scale = float(cfg.get("alpha", 1)) / float(cfg.get("r", 1)) * float(options.get("lora_scale", 1.0))
    return {"lora": str((path / "lora_weights.safetensors").resolve()), "lora_scale": scale}


def voice_files() -> dict[str, Path]:
    return {p.stem: p for p in sorted(VOICES_DIR.glob("*.wav"))} if VOICES_DIR.exists() else {}


def transcript_of(path: Path) -> str | None:
    """The clip's transcript, if it ends a sentence (see the voxcpm worker for why)."""
    txt = path.with_suffix(".txt")
    if not txt.exists():
        return None
    text = txt.read_text(encoding="utf-8").strip()
    return text if text.rstrip("\"'”’)").endswith((".", "!", "?", "…")) else None


def prompt_pad(path: Path) -> float:
    with wave.open(str(path)) as w:
        return min(PROMPT_PAD, PROMPT_PAD_SHARE * w.getnframes() / w.getframerate())


def clip_ref(path: Path, pad: float) -> dict:
    """The clip for the engine: its path (the engine reads each file once, so a request stays small) and the seconds
    of silence to put after it."""
    return {"reference_audio_path": str(path.resolve()), "reference_pad": pad}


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


def speak(text: str, clip: dict | None, transcript: str | None, options: dict, style: str = "", prev: bool = False):
    """One take. style: a delivery description, put before the text with the clip as reference only (clip should then
    be the unpadded one). prev: carry on from the engine's last take (continued, or as more reference audio for a
    styled piece)."""
    body = {"input": f"({style}){text}" if style else text, "keep_text": text,
            "cfg_value": float(options.get("cfg_value", 2.0)),
            "inference_timesteps": int(options.get("inference_timesteps", 10)),
            "seed": int(options.get("seed", time.time_ns() % 2 ** 31)), **lora_args(options)}
    if clip:
        body.update(clip)
        if transcript and not style:
            body["prompt_text"] = transcript
    if prev and not style:
        body["prev"] = True
    elif prev and clip:  # no reference to add it to without a clip: a styled piece then starts fresh
        body["prev_ref"] = True
    with client.stream("POST", "/v1/audio/speech/stream", json=body) as r:
        r.raise_for_status()
        header, odd = 44, b""  # a WAV header, then int16 PCM in pieces of any length
        for data in r.iter_bytes():
            if header:
                skip = min(header, len(data))
                data, header = data[skip:], header - skip
            data = odd + data
            cut = len(data) & ~1
            data, odd = data[:cut], data[cut:]
            if data:
                yield data


def speak_voiced(text: str, clips: list[dict | None], transcript: str | None, options: dict, style: str = "",
                 prev: bool = False):
    """speak(), holding back the take's leading silence until the voice starts. A take with no voice after MAX_LEAD
    seconds is cancelled (the engine then keeps the take before it to chain from) and tried again with the next clip
    of clips (the unpadded one) and seed."""
    seed = int(options.get("seed", time.time_ns() % 2 ** 31))
    for attempt, clip in enumerate(clips):
        held: bytes | None = b""
        silent = False
        with contextlib.closing(speak(text, clip, transcript, {**options, "seed": seed + attempt}, style, prev)) as take:
            for data in take:
                if held is None:
                    yield data
                    continue
                held += data
                if max(map(abs, array.array("h", data))) > LOUD:
                    yield held
                    held = None
                elif len(held) > MAX_LEAD * SAMPLE_RATE * 2:
                    silent = True
                    break
        if not silent:
            if held:  # a short take that ended silent: nothing to try again for
                yield held
            return
        print(f"[voxcpm-gguf] no voice after {MAX_LEAD:g}s (seed {seed + attempt}), "
              f"{'trying again' if attempt + 1 < len(clips) else 'giving up'}: {text[:80]!r}", flush=True)


def silence(seconds: float) -> bytes:
    return b"\0\0" * int(seconds * SAMPLE_RATE)


for _ in speak("Ready when you are.", None, None, {}):
    pass
print(f"[voxcpm-gguf] loaded {Path(BASE_LM).name} in {time.monotonic() - started:.1f}s, {SAMPLE_RATE} Hz, "
      f"{len(voice_files())} cloned voices" + (f", LoRAs: {', '.join(lora_dirs())}" if lora_dirs() else ""), flush=True)


def encode_voices() -> None:
    """Have the engine encode every clip ahead (it keeps the 16 most recent), so a voice's first request starts as
    fast as the next: a one-step take each, as reference and, with a transcript, padded for continuation. One clip at
    a time under the lock: a request waits for one at most."""
    for path in voice_files().values():
        transcript = transcript_of(path)
        for pad, prompt_text in [(0.0, None)] + ([(prompt_pad(path), transcript)] if transcript else []):
            body = {"input": "Hi.", "max_steps": 1, "keep": False, **clip_ref(path, pad)}
            if prompt_text:
                body["prompt_text"] = prompt_text
            with lock:
                try:
                    client.post("/v1/audio/speech/stream", json=body).raise_for_status()
                except httpx.HTTPError as e:
                    print(f"[voxcpm-gguf] {path.name}: {e}", flush=True)


threading.Thread(target=encode_voices, daemon=True).start()

app = FastAPI(title="VoxCPM2 GGUF worker")


class ClosingStream(StreamingResponse):
    """A StreamingResponse that closes its generator when the client goes away. Starlette only cancels the task: the
    generator stayed suspended, holding the lock and its engine stream, until the garbage collector got to it, and the
    next request waited for that (10-30 s after a cancelled stream)."""

    def __init__(self, gen, **kwargs):
        self.gen = gen
        super().__init__(self.pieces(), **kwargs)

    async def pieces(self):
        try:
            # Not abandoned on cancel: a cancel waits for the step, so the generator is never mid-step when closed.
            while (data := await anyio.to_thread.run_sync(next, self.gen, None)) is not None:
                yield data
        finally:
            self.gen.close()

    async def stream_response(self, send) -> None:
        try:
            await super().stream_response(send)
        finally:
            await self.body_iterator.aclose()  # cancelled while the piece was being sent: pieces() is at its yield


class SynthRequest(BaseModel):
    chunks: list[str]
    voice: str | None = None
    speed: float = 1.0  # not supported; ignored
    instructions: str | None = None
    options: dict = {}


@app.get("/health")
def health() -> dict:
    return {"status": "ok" if engine.poll() is None else "engine exited", "model": Path(BASE_LM).name,
            "sample_rate": SAMPLE_RATE}


@app.get("/voices")
def voices() -> dict:
    return {"voices": ["default", *voice_files()], "default": "default", "loras": list(lora_dirs())}


@app.post("/synthesize")
def synthesize(req: SynthRequest) -> StreamingResponse:
    path = voice_files().get(req.voice or "default")  # unknown names: the default (designed) voice
    transcript = transcript_of(path) if path and flag(req.options, "transcript", True) else None
    clips = [clip_ref(path, prompt_pad(path)), clip_ref(path, 0.0)] if path and transcript else \
        [clip_ref(path, 0.0) if path else None]
    ref_clips = [clip_ref(path, 0.0) if path else None]  # a styled piece: the clip as reference only
    style = (req.instructions or "").strip().strip("()")
    segments = [s for chunk in req.chunks for s in styled_segments(chunk, style, flag(req.options, "tags", True))]
    after = str(req.options.get("after") or "").strip()
    chain = flag(req.options, "chain", True)

    def body():
        if after:  # the text spoken just before: leave a pause instead of rushing in
            yield silence(0.35 if after.endswith((".", "!", "?", "…")) else 0.15)
        with lock:
            for i, (seg_style, seg) in enumerate(segments):
                if i:
                    yield silence(0.2)
                yield from speak_voiced(seg, ref_clips if seg_style else clips, transcript, req.options, seg_style,
                                        prev=chain and i > 0)

    return ClosingStream(body(), media_type="application/octet-stream", headers={"X-Sample-Rate": str(SAMPLE_RATE)})


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "1244")), log_level="warning")
