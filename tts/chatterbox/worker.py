"""Chatterbox (Nano or Turbo) TTS worker for the audio gateway (Memorize).

Voices: "default" (the model's built-in voice) plus every .wav in ./voices
(a 5-10 s clean clip of one speaker; the file name without .wav is the voice name).
Text may contain tags like [laugh], [chuckle], [sigh], [cough].

Internal API, bound to 127.0.0.1:
  GET  /health      200 once the model is loaded and warmed up
  GET  /voices      {"voices": [...], "default": "default"}
  POST /synthesize  {"chunks": [...], "voice": "default", "speed": 1.0, "options": {...}}
                    -> raw mono int16 PCM, streamed chunk by chunk; rate in X-Sample-Rate
                    options are passed to generate() when it accepts them (e.g. temperature, top_p).
"""
from __future__ import annotations

import copy
import inspect
import os
import threading
import time
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from chatterbox.tts_turbo import ChatterboxTurboTTS

VARIANT = os.environ.get("CHATTERBOX_VARIANT", "nano").lower()
DEVICE = os.environ.get("CHATTERBOX_DEVICE", "cuda")
if DEVICE.startswith("cuda") and not torch.cuda.is_available():
    print("[chatterbox] CUDA not available, using CPU", flush=True)
    DEVICE = "cpu"
VOICES_DIR = Path(os.environ.get("CHATTERBOX_VOICES", Path(__file__).with_name("voices")))

started = time.monotonic()
model = ChatterboxTurboTTS.from_pretrained(device=DEVICE, nano=(VARIANT == "nano"))
SAMPLE_RATE = int(model.sr)
GEN_PARAMS = set(inspect.signature(model.generate).parameters)
default_conds = copy.deepcopy(getattr(model, "conds", None))
current_voice = "default"
lock = threading.Lock()


def voice_files() -> dict[str, Path]:
    return {p.stem: p for p in sorted(VOICES_DIR.glob("*.wav"))} if VOICES_DIR.exists() else {}


def use_voice(name: str) -> None:
    """Switch conditioning once per voice change instead of re-encoding the clip for every chunk."""
    global current_voice
    if name == current_voice:
        return
    if name == "default":
        if default_conds is None:
            raise HTTPException(400, "this model has no built-in voice; add a .wav to the voices folder")
        model.conds = copy.deepcopy(default_conds)
    else:
        path = voice_files().get(name)
        if path is None:
            raise HTTPException(400, f"unknown voice '{name}'")
        model.prepare_conditionals(str(path))
    current_voice = name


def synth(text: str, options: dict):
    kwargs = {k: v for k, v in options.items() if k in GEN_PARAMS and k not in ("text", "audio_prompt_path")}
    with torch.inference_mode():
        wav = model.generate(text, **kwargs)
    return (wav.squeeze().clamp(-1, 1).cpu().numpy() * 32767).astype("<i2").tobytes()


if default_conds is not None:
    synth("Ready when you are.", {})
print(f"[chatterbox] {VARIANT} loaded on {DEVICE} in {time.monotonic() - started:.1f}s, "
      f"{SAMPLE_RATE} Hz, built-in voice: {default_conds is not None}", flush=True)

app = FastAPI(title="Chatterbox worker")


class SynthRequest(BaseModel):
    chunks: list[str]
    voice: str | None = None
    speed: float = 1.0  # not supported by Chatterbox; ignored
    options: dict = {}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": f"chatterbox-{VARIANT}", "device": DEVICE, "sample_rate": SAMPLE_RATE}


@app.get("/voices")
def voices() -> dict:
    names = (["default"] if default_conds is not None else []) + list(voice_files())
    return {"voices": names, "default": names[0] if names else None}


@app.post("/synthesize")
def synthesize(req: SynthRequest) -> StreamingResponse:
    voice = req.voice or "default"
    # OpenAI voice names (alloy, nova, ...) and unknown names fall back to the built-in voice.
    if voice != "default" and voice not in voice_files():
        voice = "default"
    with lock:
        use_voice(voice)  # errors become a 400 before streaming starts

    def body():
        for chunk in req.chunks:
            with lock:
                use_voice(voice)
                pcm = synth(chunk, req.options)
            yield pcm

    return StreamingResponse(body(), media_type="application/octet-stream", headers={"X-Sample-Rate": str(SAMPLE_RATE)})


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "1242")), log_level="warning")
