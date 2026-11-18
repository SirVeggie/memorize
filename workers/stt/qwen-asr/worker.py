"""Qwen3-ASR-0.6B worker for Memorize (Memorize).

Runs llama.cpp's llama-server with the model as a child process (it has no transcription endpoint of its own: audio
goes in as a chat message) and adapts it to Memorize's STT worker contract:

  GET  /health
  POST /v1/audio/transcriptions   OpenAI multipart: file, model, response_format (json | text | verbose_json),
                                  language, prompt. Any audio format PyAV/ffmpeg reads.

Audio is decoded to 16 kHz mono WAV first. Long recordings are cut into pieces of about CHUNK_SECONDS at the
quietest moment near each cut and transcribed one after another. The model's "language English<asr_text>..." header
is stripped; the language is returned in verbose_json.
"""
from __future__ import annotations

import base64
import io
import os
import re
import socket
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import av
import httpx
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse

HERE = Path(__file__).resolve().parent
LLAMA_SERVER = Path(os.environ.get("QWEN_ASR_SERVER", "C:/llama.cpp/releases/b11574-v264/bin/llama-server.exe")).resolve()
MODELS = Path(os.environ.get("QWEN_ASR_MODELS", r"C:\llm-models\asr"))
MODEL = MODELS / os.environ.get("QWEN_ASR_MODEL", "Qwen3-ASR-0.6B-Q8_0.gguf")
MMPROJ = MODELS / os.environ.get("QWEN_ASR_MMPROJ", "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf")
CTX = int(os.environ.get("QWEN_ASR_CTX", "8192"))
CHUNK_SECONDS = float(os.environ.get("QWEN_ASR_CHUNK_SECONDS", "60"))
RATE = 16000


# --------------------------------------------------------------------------- #
# llama-server, in a job object so it dies with this worker (Memorize stops workers with TerminateProcess).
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


started = time.monotonic()
ENGINE_PORT = free_port()
ENGINE = f"http://127.0.0.1:{ENGINE_PORT}"
engine = subprocess.Popen(
    [str(LLAMA_SERVER), "-m", str(MODEL), "--mmproj", str(MMPROJ), "-ngl", "99", "-c", str(CTX), "-np", "1",
     "-fa", "on", "--jinja", "--alias", "qwen-asr-0.6b", "--host", "127.0.0.1", "--port", str(ENGINE_PORT)],
    cwd=LLAMA_SERVER.parent, **die_with_me())
kill_with_me(engine)
client = httpx.Client(timeout=httpx.Timeout(600, connect=5))
while True:
    if engine.poll() is not None:
        sys.exit(f"[qwen-asr] llama-server exited with code {engine.returncode} while starting")
    try:
        if client.get(f"{ENGINE}/health").status_code == 200:
            break
    except httpx.HTTPError:
        pass
    time.sleep(0.25)
lock = threading.Lock()


# --------------------------------------------------------------------------- #
# Audio
# --------------------------------------------------------------------------- #
def decode_audio(data: bytes) -> np.ndarray:
    """Any container/codec -> 16 kHz mono float32."""
    out = []
    with av.open(io.BytesIO(data)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError("no audio stream")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        for frame in container.decode(stream):
            for f in resampler.resample(frame):
                out.append(f.to_ndarray().reshape(-1))
        for f in resampler.resample(None):
            out.append(f.to_ndarray().reshape(-1))
    if not out:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(out).astype(np.float32) / 32768


def wav_bytes(x: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def pieces(x: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) samples of about CHUNK_SECONDS each, cut at the quietest 20 ms within 5 s of each cut."""
    size, hop, look = int(CHUNK_SECONDS * RATE), RATE // 50, 5 * RATE
    bounds, start = [], 0
    while len(x) - start > size + look:
        lo, hi = start + size - look, start + size + look
        n = (hi - lo) // hop
        energy = np.mean(x[lo: lo + n * hop].reshape(n, hop) ** 2, axis=1)
        cut = lo + int(np.argmin(energy)) * hop
        bounds.append((start, cut))
        start = cut
    bounds.append((start, len(x)))
    return bounds


HEADER = re.compile(r"^\s*language\s+([^<\n]*?)\s*<asr_text>", re.IGNORECASE)


# The languages Qwen3-ASR transcribes (its model card), by ISO 639 code, with the name its answer starts with
# ("language English<asr_text>..."). A language hint starts the answer with that header, so the model goes on in it.
LANGUAGES = {"en": "English", "zh": "Chinese", "yue": "Cantonese", "ar": "Arabic", "de": "German", "fr": "French",
             "es": "Spanish", "pt": "Portuguese", "id": "Indonesian", "it": "Italian", "ko": "Korean", "ru": "Russian",
             "th": "Thai", "vi": "Vietnamese", "ja": "Japanese", "tr": "Turkish", "hi": "Hindi", "ms": "Malay",
             "nl": "Dutch", "sv": "Swedish", "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech",
             "fil": "Filipino", "fa": "Persian", "el": "Greek", "hu": "Hungarian", "mk": "Macedonian", "ro": "Romanian"}


def transcribe(x: np.ndarray, prompt: str | None, language: str | None = None) -> tuple[str, str | None]:
    """Text and detected language of one piece. `language`: a name from LANGUAGES to transcribe in."""
    messages = []
    if prompt:  # context for names and terms
        messages.append({"role": "system", "content": prompt})
    messages.append({"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav_bytes(x)).decode(), "format": "wav"}}]})
    if language:  # llama-server continues a final assistant message
        messages.append({"role": "assistant", "content": f"language {language}<asr_text>"})
    with lock:
        r = client.post(f"{ENGINE}/v1/chat/completions", json={"messages": messages, "temperature": 0})
    if r.status_code != 200:
        raise HTTPException(502, f"qwen-asr: {r.text[:300]}")
    text = r.json()["choices"][0]["message"]["content"] or ""
    m = HEADER.match(text)
    detected = m.group(1).strip() if m else language
    text = text[m.end():] if m else text.replace("<asr_text>", "")
    return text.strip(), (detected if detected and detected.lower() != "none" else None)


# Warm up (first request otherwise pays for the CUDA graph setup)
transcribe(np.zeros(RATE, dtype=np.float32), None)
print(f"[qwen-asr] loaded {MODEL.name} in {time.monotonic() - started:.1f}s (llama-server on {ENGINE_PORT})", flush=True)

app = FastAPI(title="Qwen3-ASR worker")


@app.get("/health")
def health() -> dict:
    if engine.poll() is not None:
        raise HTTPException(503, "llama-server exited")
    return {"status": "ok", "model": MODEL.stem}


@app.post("/v1/audio/transcriptions")
def transcriptions(file: UploadFile = File(...), model: str = Form("qwen-asr-0.6b"),
                   response_format: str = Form("json"), language: str | None = Form(None),
                   prompt: str | None = Form(None), temperature: float | None = Form(None)):
    if response_format not in ("json", "text", "verbose_json"):
        raise HTTPException(400, "response_format must be json, text or verbose_json")
    code = (language or "").strip().lower().replace("_", "-").split("-")[0]
    if code and code not in LANGUAGES:
        raise HTTPException(400, f"language must be one of {', '.join(LANGUAGES)} (or empty to detect it)")
    try:
        x = decode_audio(file.file.read())
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Could not decode audio: {e}") from e
    t0 = time.monotonic()
    segments, texts, detected = [], [], None
    for i, (a, b) in enumerate(pieces(x)):
        text, lang = transcribe(x[a:b], prompt, LANGUAGES.get(code))
        detected = detected or lang
        if text:
            texts.append(text)
            segments.append({"id": i, "start": round(a / RATE, 3), "end": round(b / RATE, 3), "text": text})
    text = " ".join(texts)
    if response_format == "text":
        return PlainTextResponse(text)
    if response_format == "verbose_json":
        return {"task": "transcribe", "language": detected or language, "duration": round(len(x) / RATE, 3),
                "text": text, "segments": segments, "processing_ms": round((time.monotonic() - t0) * 1000)}
    return {"text": text}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "1245")), log_level="warning")
