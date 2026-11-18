"""ZONOS3-Mini worker for Memorize.

Runs Zyphra's C++ server (repo/servers/ggml, built by build-cpu.cmd) as a child process and adapts it to
Memorize's worker contract:

  GET  /health
  GET  /voices
  POST /synthesize  {"chunks": [...], "voice", "speed", "instructions", "options": {...}}
                    -> streamed int16 mono PCM at 44.1 kHz (X-Sample-Rate)

Voices: the repo's English default voices (cillian, imogen, jett, morgana, rupert, sakura, savannah, thaddeus, willow,
wyatt) and one cloned voice per clip in voices/<name>.wav|mp3|flac|ogg (5-30 s of clean speech).
Style tags like [whispering] or [happy] become steering controls (TAG_CONTROLS). speed maps to the speaking-rate
condition. Options: v2 GenerateRequest fields such as language, seed, controls, temperature (see guides/zonos3.md).
"""
from __future__ import annotations

import base64
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
GGML = HERE / "repo" / "servers" / "ggml"
BUILD = GGML / os.environ.get("ZONOS_BUILD", "build-cpu")
BACKEND = os.environ.get("ZONOS_BACKEND", "cpu")  # cpu | gpu (a GPU build: ZONOS_BUILD=build-cuda)
BACKBONE = GGML / "gguf" / os.environ.get("ZONOS_BACKBONE", "backbone-ptq.gguf")
DEFAULT_VOICES = HERE / "repo" / "assets" / "default_voices" / "English"
CLONE_DIR = HERE / "voices"
AUDIO_EXT = (".wav", ".mp3", ".flac", ".ogg")
DEFAULT_VOICE = os.environ.get("ZONOS_DEFAULT_VOICE", "savannah")
SAMPLE_RATE = 44100
NORMAL_RATE = 14.5  # speaking_rate condition (UTF-8 bytes per second) of ordinary speech; speed 1.0
# Request fields a client may set through "options" (the rest of the v2 GenerateRequest is the worker's).
OPTION_KEYS = {"language", "seed", "controls", "control_spans", "temperature", "top_p", "top_k", "min_p",
               "repetition_penalty", "text_normalization", "condition_values", "condition_buckets", "headroom_db",
               "steer_hold", "steer_onset_seconds", "steer_ramp_seconds", "speaker_cfg_scale", "decoder",
               "start_immediately", "max_tokens", "speaker_mode", "controls_cfg_scale"}

# Style tags -> steering controls (hidden-space sets, which work with every voice). Doses sit at the top of the repo
# guide's range for the base model (angry / happy x2-3, sad x4-6, calm x4, scared x8, confused x2; whisper x2 is
# strong, x4 breaks speech): measured on the shipped voices (reference mode), lower doses of whisper, sad and
# expressive barely changed the audio. Option "tag_strength" scales them all per request.
# A tag anywhere in a chunk applies to the whole chunk. Memorize repeats the active style on later chunks until
# [normal], and when streaming text in (WS /tts/v1/stream) it starts a new chunk at a style tag.
TAG_CONTROLS: dict[str, dict[str, float]] = {
    "whispering": {"delivery.whisper": 2.5},
    "loud": {"delivery.loud": 3.0},
    "fast": {"delivery.tempo": 1.2},
    "slow": {"delivery.tempo": -1.2},
    "conversational": {"delivery.conversational": 4.0},
    "expressive": {"expressive.expressive": 14.0},
    "happy": {"emotions.happy": 3.0},
    "excited": {"mood.valence": 3.0, "mood.arousal": 3.0},
    "angry": {"emotions.angry": 3.0},
    "sad": {"emotions.sad": 6.0},
    "calm": {"emotions.serene": 4.0},
    "scared": {"emotions.scared": 8.0},
    "confused": {"emotions.confused": 2.5},
    "surprised": {"emotions.surprised": 3.0},
    "hesitant": {"disfluency.disfluent": 6.0},
}
TAG = re.compile(r"\[([A-Za-z][A-Za-z ]*)\](?!\()")

# Steering sliders (option "steering", e.g. {"pace": 1, "happy": 3}; Memorize publishes them in the model's settings)
# -> controls. From Zonos' own UI table (repo/studio/src/fixtures/controls.json "ui"): a slider's negative side uses
# its first set of directions and the positive side its second, each times the slider's distance from 0. Only
# hidden-space sets, which work with every voice.
STEERING: dict[str, tuple[dict[str, float], dict[str, float]]] = {
    "projection": ({"delivery.whisper": 1}, {"delivery.loud": 1}),
    "pace": ({"delivery.tempo": -1}, {"delivery.tempo": 1}),
    "chatty": ({"delivery.conversational": -1}, {"delivery.conversational": 1}),
    "hesitant": ({"disfluency.disfluent": -1}, {"disfluency.disfluent": 1}),
    "lively": ({"expressive.expressive": -1}, {"expressive.expressive": 1}),
    "valence": ({"mood.valence": -1}, {"mood.valence": 1}),
    "arousal": ({"mood.arousal": -1}, {"mood.arousal": 1}),
    "angry": ({}, {"emotions.angry": 1}),
    "happy": ({}, {"emotions.happy": 1}),
    "sad": ({}, {"emotions.sad": 1}),
    "calm": ({}, {"emotions.serene": 1}),
    "scared": ({}, {"emotions.scared": 1}),
    "confused": ({}, {"emotions.confused": 1}),
}


def steering_controls(values: object) -> dict[str, float]:
    if not values:
        return {}
    if not isinstance(values, dict):
        raise HTTPException(400, "steering must be an object like {\"pace\": 1, \"happy\": 3}")
    out: dict[str, float] = {}
    for name, value in values.items():
        if name not in STEERING:
            raise HTTPException(400, f"unknown steering control '{name}'; use {', '.join(STEERING)}")
        try:
            v = float(value)
        except (TypeError, ValueError):
            raise HTTPException(400, f"steering.{name} must be a number") from None
        for direction, factor in STEERING[name][v > 0].items():
            out[direction] = out.get(direction, 0.0) + factor * abs(v)
    return out


def add_controls(*parts: dict | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in parts:
        for direction, dose in (part or {}).items():
            out[direction] = out.get(direction, 0.0) + dose
    return out


def tag_controls(text: str) -> tuple[str, dict[str, float]]:
    """The text without known style tags, and the controls of the last one."""
    controls: dict[str, float] = {}

    def strip(m: re.Match) -> str:
        name = m.group(1).strip().lower()
        if name in TAG_CONTROLS:
            controls.clear()
            controls.update(TAG_CONTROLS[name])
            return ""
        return m.group(0)

    return " ".join(TAG.sub(strip, text).split()), controls


# --------------------------------------------------------------------------- #
# The C++ server, in a job object so it dies with this worker (Memorize stops workers with TerminateProcess).
# --------------------------------------------------------------------------- #
def kill_with_me(proc: subprocess.Popen) -> None:
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

    class Basic(ctypes.Structure):
        _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
                    ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", wintypes.DWORD),
                    ("f", ctypes.c_size_t), ("g", wintypes.DWORD), ("h", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", ctypes.c_ulonglong * 6),
                    ("i", ctypes.c_size_t), ("j", ctypes.c_size_t), ("k", ctypes.c_size_t), ("l", ctypes.c_size_t)]

    info = Extended()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    job = k32.CreateJobObjectW(None, None)
    if job and k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        k32.AssignProcessToJobObject(job, int(proc._handle))  # type: ignore[attr-defined]
        globals()["_job"] = job  # keep the handle open for this process's lifetime


def die_with_me() -> dict:
    """Popen arguments that make the engine die with this worker on Linux (Windows: kill_with_me once started)."""
    if sys.platform == "win32":
        return {}
    import ctypes
    import signal
    return {"preexec_fn": lambda: ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)}  # PR_SET_PDEATHSIG


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def ffmpeg_exe() -> str | None:
    """The engine decodes cloning clips with ffmpeg: the one bundled with imageio-ffmpeg, unless set or on PATH."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


started = time.monotonic()
ENGINE_PORT = free_port()
ENGINE = f"http://127.0.0.1:{ENGINE_PORT}"
engine_env = {**os.environ, "PATH": f"{BUILD / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}",
              "LD_LIBRARY_PATH": f"{BUILD / 'bin'}{os.pathsep}{os.environ.get('LD_LIBRARY_PATH', '')}"}
if "ZONOS3_FFMPEG" not in engine_env and (ffmpeg := ffmpeg_exe()):
    engine_env["ZONOS3_FFMPEG"] = ffmpeg
engine = subprocess.Popen(
    [str(BUILD / ("zonos3-server.exe" if sys.platform == "win32" else "zonos3-server")), str(BACKBONE), f"--{BACKEND}", "--host", "127.0.0.1",
     "--port", str(ENGINE_PORT), "--tts-default-voices-dir", str(DEFAULT_VOICES)],
    cwd=GGML, env=engine_env, **die_with_me())
kill_with_me(engine)
# One engine session for everything: voices registered from clips live in it.
client = httpx.Client(timeout=httpx.Timeout(None, connect=5), headers={"X-TTS-Session-ID": "audio-gateway"})
while True:
    if engine.poll() is not None:
        sys.exit(f"[zonos3] engine exited with code {engine.returncode} while starting")
    try:
        if client.get(f"{ENGINE}/v2/speakers").status_code == 200:
            break
    except httpx.HTTPError:
        pass
    time.sleep(0.25)

# "Savannah en American F 1" -> savannah
BUILTIN = {s["label"].split()[0].lower(): s["id"] for s in client.get(f"{ENGINE}/v2/speakers").json()["speakers"]}
STEER_ENGINE = bool(client.get(f"{ENGINE}/v2/capabilities").json().get("steering", {}).get("enabled", True))


def clone_voices() -> dict[str, Path]:
    if not CLONE_DIR.is_dir():
        return {}
    return {p.stem.lower(): p for p in sorted(CLONE_DIR.iterdir()) if p.suffix.lower() in AUDIO_EXT}


_clips: dict[tuple[str, float], str] = {}  # (path, mtime) -> the engine's speaker id for the clip


def clip_speaker(path: Path) -> str:
    """Registers a cloning clip with the engine once (it decodes it and computes the speaker embedding), so later
    requests reuse the result instead of sending and re-encoding the clip every time."""
    key = (str(path), path.stat().st_mtime)
    if key not in _clips:
        r = client.post(f"{ENGINE}/v2/speakers", json={
            "label": path.stem, "speaker_audio_name": path.name,
            "speaker_audio_base64": base64.b64encode(path.read_bytes()).decode()})
        if r.status_code != 200:
            raise HTTPException(400, f"zonos3 engine could not use voices/{path.name}: {r.text[:300]}")
        _clips[key] = r.json()["id"]
    return _clips[key]


def speaker_fields(name: str | None) -> dict:
    """The request's speaker fields for a voice name; unknown names use the default voice."""
    name = (name or DEFAULT_VOICE).lower()
    path = clone_voices().get(name)
    if path is not None:
        # A clip clones through the speaker encoder (embedding mode). The shipped voices default to their reference
        # codes (closer to the voice); options.speaker_mode "embedding" switches them (tags act more strongly).
        return {"speaker_embedding_id": clip_speaker(path), "speaker_mode": "embedding"}
    sid = BUILTIN.get(name) or BUILTIN.get(DEFAULT_VOICE) or next(iter(BUILTIN.values()), None)
    return {"speaker_embedding_id": sid} if sid else {}


def start(text: str, voice: dict, speed: float, options: dict) -> httpx.Response | None:
    """Sends one chunk to the engine. Returns its open streaming response (None for a chunk that was only tags);
    an engine error (e.g. a clip it cannot read) is raised here, before any audio was sent."""
    request = {k: v for k, v in options.items() if k in OPTION_KEYS and v is not None}
    text, controls = tag_controls(text)
    if not text:
        return None
    steer = steering_controls(options.get("steering"))
    if steer and not STEER_ENGINE:
        raise HTTPException(400, "this Zonos engine has no steering bundle, so steering is unavailable")
    if steer:  # the sliders add to the client's raw controls
        request["controls"] = add_controls(request.get("controls"), steer)
    if controls and STEER_ENGINE:  # a tag's controls add on top
        try:
            strength = float(options.get("tag_strength", 1.0))
        except (TypeError, ValueError):
            raise HTTPException(400, "tag_strength must be a number") from None
        request["controls"] = add_controls(request.get("controls"), {k: v * strength for k, v in controls.items()})
    if abs(speed - 1.0) > 0.01:
        rate = NORMAL_RATE * min(max(speed, 0.5), 2.0)
        request["condition_values"] = {**(request.get("condition_values") or {}), "speaking_rate": rate}
    request.update(voice, text=text, stream=True)
    r = client.send(client.build_request("POST", f"{ENGINE}/v2/generate", json=request), stream=True)
    if r.status_code != 200:
        detail = r.read().decode("utf-8", "replace")[:500]
        r.close()
        raise HTTPException(r.status_code, f"zonos3 engine: {detail}")
    return r


def pcm16(r: httpx.Response | None):
    """Yields int16 PCM bytes as the engine streams float32 samples."""
    if r is None:
        return
    try:
        rest = b""
        for piece in r.iter_bytes():
            piece = rest + piece
            cut = len(piece) // 4 * 4
            rest = piece[cut:]
            if cut:
                pcm = np.nan_to_num(np.frombuffer(piece[:cut], dtype="<f4"))
                yield (np.clip(pcm, -1, 1) * 32767).round().astype("<i2").tobytes()
    finally:
        r.close()


def synth(text: str, voice: dict, speed: float, options: dict):
    yield from pcm16(start(text, voice, speed, options))


for text in ("Ready when you are.", "This longer sentence warms up the model, so that the first real reply is quick."):
    for _ in synth(text, speaker_fields(None), 1.0, {}):
        pass
print(f"[zonos3] engine on {BACKEND} ready in {time.monotonic() - started:.1f}s, {len(BUILTIN)} voices + "
      f"{len(clone_voices())} cloned, steering={'on' if STEER_ENGINE else 'off'}", flush=True)

app = FastAPI(title="ZONOS3-Mini worker")


class SynthRequest(BaseModel):
    chunks: list[str]
    voice: str | None = None
    speed: float = 1.0
    instructions: str | None = None  # not supported
    options: dict = {}


@app.get("/health")
def health() -> dict:
    if engine.poll() is not None:
        raise HTTPException(503, "engine exited")
    return {"status": "ok", "model": "zonos3-mini", "backend": BACKEND, "sample_rate": SAMPLE_RATE}


@app.get("/voices")
def voices() -> dict:
    return {"voices": [*BUILTIN, *clone_voices()], "default": DEFAULT_VOICE}


@app.post("/synthesize")
def synthesize(req: SynthRequest) -> StreamingResponse:
    try:
        voice = speaker_fields(req.voice)
    except OSError as e:
        raise HTTPException(400, f"could not read voice: {e}") from e
    # Start the first chunk before answering, so an engine error is a proper error response, not an empty stream.
    first = next(((i, r) for i, c in enumerate(req.chunks) if (r := start(c, voice, req.speed, req.options))), None)
    if first is None:
        raise HTTPException(400, "nothing to say (the text was only tags)")

    def body():
        yield from pcm16(first[1])
        for chunk in req.chunks[first[0] + 1:]:
            yield from synth(chunk, voice, req.speed, req.options)

    return StreamingResponse(body(), media_type="application/octet-stream", headers={"X-Sample-Rate": str(SAMPLE_RATE)})


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "1244")), log_level="warning")
