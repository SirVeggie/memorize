"""Moonshine speech-to-text server.

Endpoints:
  GET  /health                    model info, no auth
  POST /v1/audio/transcriptions   OpenAI-compatible file upload (multipart "file")
  WS   /v1/stream                 live streaming: send PCM16 LE mono frames,
                                  receive JSON {"type": "partial"|"final", ...}

Auth: if MOONSHINE_API_KEY is set (env or .env next to this file), requests need
"Authorization: Bearer <key>". WebSocket clients may pass ?token=<key> instead.
"""
from __future__ import annotations

import asyncio
import io
import os
import threading
import time
from pathlib import Path

import av
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse
from starlette.concurrency import run_in_threadpool

from moonshine_voice import ModelArch, get_model_for_language
from moonshine_voice.transcriber import LineCompleted, LineTextChanged, Transcriber


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"'))


load_env_file(Path(__file__).with_name(".env"))

LANGUAGE = os.environ.get("MOONSHINE_LANGUAGE", "en")
# 5 = medium streaming, 4 = small streaming (lighter on CPU).
MODEL_ARCH = ModelArch(int(os.environ.get("MOONSHINE_MODEL_ARCH", "5")))
API_KEY = os.environ.get("MOONSHINE_API_KEY", "").strip() or None
SAMPLE_RATE = 16000

model_path, model_arch = get_model_for_language(wanted_language=LANGUAGE, wanted_model_arch=MODEL_ARCH)
transcriber = Transcriber(model_path=model_path, model_arch=model_arch)
# The C library is not documented as thread-safe; serialize every call into it.
engine_lock = threading.Lock()

app = FastAPI(title="Moonshine STT")


def check_key(token: str | None) -> bool:
    return API_KEY is None or token == API_KEY


def bearer(header: str | None) -> str | None:
    if header and header.lower().startswith("bearer "):
        return header[7:].strip()
    return None


def require_api_key(request: Request) -> None:
    if not check_key(bearer(request.headers.get("authorization"))):
        raise HTTPException(status_code=401, detail="Invalid or missing API key", headers={"WWW-Authenticate": "Bearer"})


def decode_audio(data: bytes) -> np.ndarray:
    """Decode any container/codec PyAV understands to 16 kHz mono float32."""
    resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
    chunks = []
    with av.open(io.BytesIO(data)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError("no audio stream found")
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise ValueError("audio is empty")
    return np.concatenate(chunks).astype(np.float32)


def transcribe_samples(samples: np.ndarray):
    with engine_lock:
        return transcriber.transcribe_without_streaming(samples.tolist(), SAMPLE_RATE)


def line_json(line) -> dict:
    return {
        "id": line.line_id,
        "text": line.text,
        "start": round(line.start_time, 3),
        "duration": round(line.duration, 3),
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "language": LANGUAGE,
        "model_arch": model_arch.name.lower(),
        "auth": API_KEY is not None,
    }


@app.post("/v1/audio/transcriptions", dependencies=[Depends(require_api_key)])
async def transcriptions(
    file: UploadFile = File(...),
    model: str = Form("moonshine"),
    response_format: str = Form("json"),
    language: str | None = Form(None),
    prompt: str | None = Form(None),
    temperature: float | None = Form(None),
):
    data = await file.read()
    try:
        samples = await run_in_threadpool(decode_audio, data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not decode audio: {e}")

    started = time.monotonic()
    transcript = await run_in_threadpool(transcribe_samples, samples)
    elapsed_ms = round((time.monotonic() - started) * 1000)

    lines = [line for line in transcript.lines if line.text.strip()]
    text = " ".join(line.text.strip() for line in lines)
    if response_format == "text":
        return PlainTextResponse(text)
    if response_format == "verbose_json":
        return {
            "task": "transcribe",
            "language": LANGUAGE,
            "duration": round(len(samples) / SAMPLE_RATE, 3),
            "text": text,
            "segments": [line_json(line) for line in lines],
            "processing_ms": elapsed_ms,
        }
    if response_format != "json":
        raise HTTPException(status_code=400, detail="response_format must be json, text or verbose_json")
    return {"text": text}


@app.websocket("/v1/stream")
async def stream(ws: WebSocket):
    """Live transcription.

    Query: ?rate=<input sample rate, default 16000>&token=<api key>
    Client -> server: binary frames of mono 16-bit little-endian PCM;
                      text "stop" to flush and get the remaining finals.
    Server -> client: {"type": "ready"}, then {"type": "partial"|"final", id, text, start, duration},
                      and {"type": "done"} after a stop.
    """
    token = ws.query_params.get("token") or bearer(ws.headers.get("authorization"))
    if not check_key(token):
        await ws.close(code=4401, reason="Invalid or missing API key")
        return
    try:
        rate = int(ws.query_params.get("rate", SAMPLE_RATE))
    except ValueError:
        await ws.close(code=4400, reason="rate must be an integer")
        return

    await ws.accept()
    events: list[dict] = []

    def on_event(event) -> None:
        if isinstance(event, LineCompleted):
            events.append({"type": "final", **line_json(event.line)})
        elif isinstance(event, LineTextChanged) and not event.line.is_complete:
            events.append({"type": "partial", **line_json(event.line)})

    def open_stream():
        with engine_lock:
            s = transcriber.create_stream()
            s.add_listener(on_event)
            s.start()
            return s

    def feed(pcm: bytes) -> None:
        samples = (np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0).tolist()
        with engine_lock:
            s.add_audio(samples, rate)

    def finish() -> None:
        with engine_lock:
            s.stop()

    def restart() -> None:
        with engine_lock:
            s.start()

    async def flush() -> None:
        while events:
            await ws.send_json(events.pop(0))

    s = await run_in_threadpool(open_stream)
    try:
        await ws.send_json({"type": "ready", "sample_rate": rate})
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes"):
                await run_in_threadpool(feed, msg["bytes"])
                await flush()
            elif msg.get("text", "").strip().lower() in ("stop", '{"type":"stop"}', '{"type": "stop"}'):
                await run_in_threadpool(finish)
                await flush()
                await ws.send_json({"type": "done"})
                # Ready for another utterance on the same connection.
                await run_in_threadpool(restart)
    except WebSocketDisconnect:
        pass
    finally:
        def close():
            with engine_lock:
                s.close()

        await run_in_threadpool(close)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("MOONSHINE_HOST", "0.0.0.0"),
        port=int(os.environ.get("MOONSHINE_PORT", "1236")),
    )
