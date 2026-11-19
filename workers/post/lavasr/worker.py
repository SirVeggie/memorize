"""LavaSR enhancer worker for Memorize (Memorize).

Upsamples TTS output to 48 kHz with LavaSR (bandwidth extension: it adds the missing high
frequencies). LavaSR itself works from 16 kHz input, so for 24 kHz TTS output the original
audio is kept up to just below its Nyquist frequency (CUTOFF) and only the band above that
comes from LavaSR. Input at 44.1 kHz or more is passed through (resampled to 48 kHz).
mode=rebuild: any input, 48 kHz included, goes down to 16 kHz and LavaSR rebuilds everything above 8 kHz, keeping
none of the original's top end (a clean-up pass for grainy or noisy output); denoise=1 also runs LavaSR's denoiser
first.

LavaSR has no streaming mode, so the stream is cut into short blocks, each processed with
some audio around it for context, and the blocks are joined with a short crossfade.

Internal API, bound to 127.0.0.1:
  GET /health
  WS  /process?rate=<input sample rate>[&mode=upsample|rebuild][&denoise=1]
      -> {"type": "ready", "sample_rate": 48000}
      client sends binary mono int16 PCM, then the text "end"
      server sends binary mono int16 PCM at 48 kHz, then {"type": "done"}
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
import torchaudio
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from LavaSR.enhancer.linkwitz_merge import FastLRMerge
from LavaSR.model import LavaEnhance2

DEVICE = os.environ.get("LAVASR_DEVICE", "cuda")
if DEVICE.startswith("cuda") and not torch.cuda.is_available():
    print("[lavasr] CUDA not available, using CPU", flush=True)
    DEVICE = "cpu"
OUT_RATE = 48000
BLOCK_S = float(os.environ.get("LAVASR_BLOCK", "0.5"))     # audio emitted per step
CONTEXT_S = float(os.environ.get("LAVASR_CONTEXT", "0.25"))  # extra audio on each side of a block
FADE_S = 0.02                                                # crossfade between blocks
TRANSITION_BINS = 1024  # crossover width, in FFT bins of a processing window (~1 Hz each at 1 s windows)

started = time.monotonic()
lava = LavaEnhance2("YatharthS/LavaSR", DEVICE)
# What LavaSR's own load_audio() sets up for 16 kHz input: keep the input below 8 kHz.
lava.bwe_model.lr_refiner = FastLRMerge(device=DEVICE, cutoff=8000, transition_bins=TRANSITION_BINS)
crossovers: dict[int, FastLRMerge] = {}


def crossover(rate: int) -> FastLRMerge:
    if rate not in crossovers:
        crossovers[rate] = FastLRMerge(device=DEVICE, cutoff=rate // 2 - 500, transition_bins=TRANSITION_BINS)
    return crossovers[rate]


def enhance(x: np.ndarray, rate: int, rebuild: bool = False, denoise: bool = False) -> np.ndarray:
    """float32 mono at `rate` -> float32 mono at 48 kHz, exactly len(x) * 48000 / rate samples."""
    n_out = round(len(x) * OUT_RATE / rate)
    t = torch.from_numpy(x).to(DEVICE).unsqueeze(0)
    with torch.inference_mode():
        original = torchaudio.functional.resample(t, rate, OUT_RATE)
        n = original.shape[-1]
        if rate < 44100 or rebuild:
            low = t if rate == 16000 else torchaudio.functional.resample(t, rate, 16000)
            lava_out = lava.enhance(low, denoise=denoise).reshape(1, -1)
            n = min(lava_out.shape[-1], original.shape[-1])
            if 16000 < rate and not rebuild:  # keep the original's real content up to just below its Nyquist frequency
                original = crossover(rate)(lava_out[:, :n].float(), original[:, :n].float())
            else:
                original = lava_out[:, :n]
        out = original.reshape(-1)[:n_out].float().cpu().numpy()
    if len(out) < n_out:
        out = np.pad(out, (0, n_out - len(out)))
    return out


class StreamEnhancer:
    """Feeds PCM in, gets enhanced PCM out in blocks, joined with crossfades."""

    def __init__(self, rate: int, rebuild: bool = False, denoise: bool = False) -> None:
        self.rate, self.rebuild, self.denoise = rate, rebuild, denoise
        self.ratio = OUT_RATE / rate
        self.block = int(BLOCK_S * rate)
        self.ctx = int(CONTEXT_S * rate)
        self.fade = int(FADE_S * rate)
        self.buf = np.zeros(0, dtype=np.float32)
        self.offset = 0  # absolute input index of buf[0]
        self.pos = 0     # absolute input index of the next block
        self.tail: np.ndarray | None = None  # output past the last block, to crossfade into the next

    def _window(self, start: int, end: int) -> tuple[np.ndarray, int]:
        """Input from start - ctx to end + ctx (zero-padded at the edges); returns it and the pad before start."""
        lo = start - self.ctx
        avail_lo = max(lo, self.offset)
        avail_hi = min(end + self.ctx, self.offset + len(self.buf))
        piece = self.buf[avail_lo - self.offset: avail_hi - self.offset]
        pre = np.zeros(avail_lo - lo, dtype=np.float32)
        post = np.zeros((end + self.ctx) - avail_hi, dtype=np.float32)
        return np.concatenate([pre, piece, post]), self.ctx

    def _emit(self, start: int, length: int, last: bool) -> np.ndarray:
        extra = 0 if last else self.fade
        window, lead = self._window(start, start + length + extra)
        out = enhance(window, self.rate, self.rebuild, self.denoise)
        o0 = round(lead * self.ratio)
        o_len = round(length * self.ratio)
        o_extra = round(extra * self.ratio)
        region = out[o0: o0 + o_len + o_extra]
        body, tail = region[:o_len].copy(), region[o_len:]
        if self.tail is not None and len(self.tail):
            k = min(len(self.tail), len(body))
            ramp = np.linspace(0.0, 1.0, k, dtype=np.float32)
            body[:k] = self.tail[:k] * (1 - ramp) + body[:k] * ramp
        self.tail = tail
        return body

    def push(self, pcm: bytes, final: bool = False) -> bytes:
        if pcm:
            self.buf = np.concatenate([self.buf, np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0])
        end = self.offset + len(self.buf)
        outs = []
        while end - self.pos >= self.block + self.ctx + self.fade:
            outs.append(self._emit(self.pos, self.block, last=False))
            self.pos += self.block
        if final and end > self.pos:
            outs.append(self._emit(self.pos, end - self.pos, last=True))
            self.pos = end
        # Drop input no longer needed as context.
        keep_from = max(self.offset, self.pos - self.ctx)
        self.buf = self.buf[keep_from - self.offset:]
        self.offset = keep_from
        if not outs:
            return b""
        return (np.clip(np.concatenate(outs), -1, 1) * 32767).astype("<i2").tobytes()


# Warm up (CUDA kernels, FFT plans) so the first request is fast.
_warm = StreamEnhancer(24000)
_warm.push((np.random.default_rng(0).standard_normal(36000) * 1000).astype("<i2").tobytes(), final=True)
_warm = StreamEnhancer(48000, rebuild=True, denoise=True)  # and the denoiser
_warm.push((np.random.default_rng(0).standard_normal(72000) * 1000).astype("<i2").tobytes(), final=True)
print(f"[lavasr] loaded on {DEVICE} in {time.monotonic() - started:.1f}s", flush=True)

app = FastAPI(title="LavaSR worker")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": "LavaSR v2", "device": DEVICE, "sample_rate": OUT_RATE}


@app.websocket("/process")
async def enhance_ws(ws: WebSocket) -> None:
    rate = int(ws.query_params.get("rate", "24000"))
    denoise = ws.query_params.get("denoise") == "1"
    rebuild = ws.query_params.get("mode") == "rebuild" or denoise
    await ws.accept()
    stream = StreamEnhancer(rate, rebuild, denoise)
    await ws.send_json({"type": "ready", "sample_rate": OUT_RATE})
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            if msg.get("bytes"):
                out = await run_in_threadpool(stream.push, msg["bytes"])
                if out:
                    await ws.send_bytes(out)
            elif msg.get("text") == "end":
                out = await run_in_threadpool(stream.push, b"", True)
                if out:
                    await ws.send_bytes(out)
                await ws.send_json({"type": "done"})
                return
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "1244")), log_level="warning")
