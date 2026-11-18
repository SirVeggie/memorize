"""Kokoro-82M TTS worker for the audio gateway (Memorize).

Internal API, bound to 127.0.0.1:
  GET  /health      200 once the model is loaded and warmed up
  GET  /voices      {"voices": [...], "default": "..."}
  POST /synthesize  {"chunks": [...], "voice": "af_heart", "speed": 1.0, "options": {}}
                    -> raw mono int16 PCM, streamed chunk by chunk; rate in X-Sample-Rate
"""
from __future__ import annotations

import os
import threading
import time

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from kokoro import KModel, KPipeline

REPO = "hexgrad/Kokoro-82M"
SAMPLE_RATE = 24000
DEVICE = os.environ.get("KOKORO_DEVICE", "cuda")
if DEVICE.startswith("cuda") and not torch.cuda.is_available():
    print("[kokoro] CUDA not available, using CPU", flush=True)
    DEVICE = "cpu"
DEFAULT_VOICE = os.environ.get("KOKORO_DEFAULT_VOICE", "af_heart")
# First letter of a voice is its language: a=US English, b=UK English, e=es, f=fr, h=hi, i=it, j=ja, p=pt-br, z=zh.
# Only English is enabled; ja and zh would also need misaki[ja,zh] installed.
LANGS = set(os.environ.get("KOKORO_LANGS", "ab"))

started = time.monotonic()
model = KModel(repo_id=REPO).to(DEVICE).eval()
pipelines: dict[str, KPipeline] = {}
lock = threading.Lock()


def pipeline_for(voice: str) -> KPipeline:
    lang = voice[:1].lower()
    if lang not in LANGS:
        raise HTTPException(400, f"unknown voice '{voice}'; Kokoro voices start with one of {''.join(sorted(LANGS))}")
    if lang not in pipelines:
        pipelines[lang] = KPipeline(lang_code=lang, repo_id=REPO, model=model)
    return pipelines[lang]


def list_voices() -> list[str]:
    try:
        from huggingface_hub import list_repo_files

        names = (f[7:-3] for f in list_repo_files(REPO) if f.startswith("voices/") and f.endswith(".pt"))
        return sorted(n for n in names if n[:1] in LANGS)
    except Exception:
        return [DEFAULT_VOICE]


VOICES = list_voices()


def synth(text: str, voice: str, speed: float):
    pipe = pipeline_for(voice)
    with lock, torch.inference_mode():
        for result in pipe(text, voice=voice, speed=speed, split_pattern=None):
            if result.audio is not None:
                yield (result.audio.clamp(-1, 1).cpu().numpy() * 32767).astype("<i2").tobytes()


# Load every voice and language now, so the first sentence in any voice is as fast as the rest
# (otherwise each new voice costs a Hugging Face check plus a file load, and each language its
# pronunciation rules). Then warm up the GPU on a short and a longer sentence per language.
# /health stays unready until this finishes.
from huggingface_hub import hf_hub_download

for voice in VOICES:
    pipe = pipeline_for(voice)
    try:  # from the local cache, without asking Hugging Face whether the file changed
        path = hf_hub_download(REPO, f"voices/{voice}.pt", local_files_only=True)
        pipe.voices[voice] = torch.load(path, weights_only=True)
    except Exception:
        pipe.load_voice(voice)  # not cached yet: download
warm_voices = {v[:1]: v for v in reversed(VOICES)}
warm_voices[DEFAULT_VOICE[:1]] = DEFAULT_VOICE
for voice in warm_voices.values():
    for text in ("Ready when you are.", "This longer sentence warms up the model, so that the first real reply is quick."):
        for _ in synth(text, voice, 1.0):
            pass
print(f"[kokoro] loaded on {DEVICE} in {time.monotonic() - started:.1f}s, {len(VOICES)} voices, "
      f"languages: {''.join(sorted(pipelines))}", flush=True)

app = FastAPI(title="Kokoro worker")


class SynthRequest(BaseModel):
    chunks: list[str]
    voice: str | None = None
    speed: float = 1.0
    options: dict = {}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": "kokoro-82m", "device": DEVICE, "sample_rate": SAMPLE_RATE}


@app.get("/voices")
def voices() -> dict:
    return {"voices": VOICES, "default": DEFAULT_VOICE}


@app.post("/synthesize")
def synthesize(req: SynthRequest) -> StreamingResponse:
    voice = req.voice or DEFAULT_VOICE
    # OpenAI voice names (alloy, nova, ...) and unknown names fall back to the default voice.
    # "af_bella,af_sky" blends voices.
    if not all(v in VOICES for v in voice.split(",")):
        voice = DEFAULT_VOICE
    pipeline_for(voice)  # fail before streaming starts
    speed = min(max(req.speed, 0.5), 2.0)

    def body():
        for chunk in req.chunks:
            yield from synth(chunk, voice, speed)

    return StreamingResponse(body(), media_type="application/octet-stream", headers={"X-Sample-Rate": str(SAMPLE_RATE)})


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "1241")), log_level="warning")
