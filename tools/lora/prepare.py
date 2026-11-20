"""Training clips for a VoxCPM2 voice LoRA: download, split into voice lines, transcribe.

    python tools/lora/prepare.py <data dir> [--url URL ...] [--whisper MODEL]

Run it with the VoxCPM worker's venv (workers/tts/voxcpm/.venv), which has torch, transformers and, from
tools/lora/requirements.txt, yt-dlp and a bundled ffmpeg. The data dir lives outside git (e.g. D:\\tts-lora\\<voice>):

    source/      downloaded audio (--url, any yt-dlp URL) or audio files you put there yourself
    clips/       one 48 kHz mono wav per voice line, <source>-<n>.wav
    clips.json   per clip: source time, length, Whisper transcript and quality measures (written here)
    review.json  keep / reject and edited transcripts (written by picker.py)

Voice-line compilations already leave a gap between lines, so a clip is speech between silences of at least
--gap seconds. Lines over 30 s are split at their longest inner pause. Re-running skips sources already split, so
a second video can be added later with another --url.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 48000
HOP = RATE // 100  # 10 ms frames
AUDIO = {".opus", ".webm", ".m4a", ".mp3", ".wav", ".flac", ".ogg", ".aac", ".mka", ".mp4", ".mkv"}


def ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def download(url: str, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "yt_dlp", "-f", "bestaudio", "-x", "--audio-format", "best",
                    "--ffmpeg-location", ffmpeg(), "--no-playlist", "-o", "%(id)s.%(ext)s", url],
                   cwd=folder, check=True)


def decode(path: Path) -> np.ndarray:
    """The file as mono float32 at RATE."""
    raw = subprocess.run([ffmpeg(), "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def frame_db(x: np.ndarray) -> np.ndarray:
    n = len(x) // HOP
    rms = np.sqrt(np.mean(x[: n * HOP].reshape(n, HOP) ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-7))


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) frame ranges where mask is true."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]))


def split_long(start: int, end: int, loud: np.ndarray, max_len: int, min_part: int) -> list[tuple[int, int]]:
    """Splits [start, end) at its longest inner pause until every part is at most max_len frames."""
    if end - start <= max_len:
        return [(start, end)]
    gaps = [(b - a, a, b) for a, b in runs(~loud[start:end]) if a > min_part and end - start - b > min_part]
    if not gaps:  # no pause to split at: cut in the middle
        mid = (start + end) // 2
        return split_long(start, mid, loud, max_len, min_part) + split_long(mid, end, loud, max_len, min_part)
    _, a, b = max(gaps)
    return split_long(start, start + a, loud, max_len, min_part) + split_long(start + b, end, loud, max_len, min_part)


def segment(x: np.ndarray, gap: float, min_len: float, max_len: float) -> tuple[list[tuple[int, int]], np.ndarray, float]:
    """Voice lines as frame ranges, the per-frame dB, and the speech threshold used."""
    db = frame_db(x)
    floor = float(np.percentile(db, 10))
    threshold = max(-50.0, min(-35.0, floor + 15))
    loud = db > threshold
    lines: list[tuple[int, int]] = []
    for a, b in runs(loud):
        if lines and a - lines[-1][1] < gap * 100:
            lines[-1] = (lines[-1][0], b)
        else:
            lines.append((a, b))
    out = []
    for a, b in lines:
        for p in split_long(a, b, loud, int(max_len * 100), int(min_len * 100 / 2)):
            if p[1] - p[0] >= min_len * 100:
                out.append(p)
    return out, db, threshold


def measures(x: np.ndarray, db: np.ndarray, a: int, b: int) -> dict:
    """Loudness, the background between words (game compilations put digital silence between lines, so the gaps
    say nothing), their difference (snr), and the bandwidth: the frequency under which 99% of the energy lies
    (a low one is a muffled or low-bitrate line)."""
    inner = db[a:b]
    level, floor = float(np.percentile(inner, 90)), float(np.percentile(inner, 10))
    spec = np.abs(np.fft.rfft(x[a * HOP:b * HOP])) ** 2
    cum = np.cumsum(spec)
    bandwidth = float(np.searchsorted(cum, 0.99 * cum[-1]) * RATE / 2 / len(spec)) if cum[-1] > 0 else 0.0
    return {"level_db": round(level, 1), "floor_db": round(max(floor, -90.0), 1),
            "snr": round(min(level - max(floor, -90.0), 60.0), 1), "bandwidth": int(bandwidth)}


def transcribe(clips: list[dict], folder: Path, model_id: str, batch: int) -> None:
    """Whisper transcript and its mean token log-probability (low = unsure: noise, music, mumbling) per clip."""
    import torch
    import torchaudio
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    todo = [c for c in clips if "text" not in c]
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        audio = [torchaudio.functional.resample(torch.from_numpy(sf.read(folder / c["file"], dtype="float32")[0]),
                                                RATE, 16000).numpy() for c in part]
        feats = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features
        with torch.inference_mode():
            out = model.generate(feats.to(device, dtype), language="en", task="transcribe",
                                 return_dict_in_generate=True, output_scores=True)
            scores = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        texts = processor.batch_decode(out.sequences, skip_special_tokens=True)
        for c, text, s, seq in zip(part, texts, scores, out.sequences[:, -scores.shape[1]:]):
            real = seq != processor.tokenizer.pad_token_id
            if processor.tokenizer.eos_token_id is not None:
                real &= seq != processor.tokenizer.eos_token_id
            c["text"] = " ".join(text.split())
            c["logprob"] = round(float(s[real].float().mean()) if real.any() else -9.0, 3)
        print(f"  transcribed {min(i + batch, len(todo))}/{len(todo)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--url", action="append", default=[], help="download this first (yt-dlp, best audio)")
    ap.add_argument("--gap", type=float, default=0.45, help="silence that separates two lines, seconds")
    ap.add_argument("--min", type=float, default=1.0, help="drop lines shorter than this, seconds")
    ap.add_argument("--max", type=float, default=30.0, help="split lines longer than this, seconds")
    ap.add_argument("--pad", type=float, default=0.15, help="silence kept before and after each line, seconds")
    ap.add_argument("--whisper", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    source, clip_dir, meta = args.data / "source", args.data / "clips", args.data / "clips.json"
    for url in args.url:
        download(url, source)
    clips: list[dict] = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else []
    done = {c["source"] for c in clips}
    clip_dir.mkdir(parents=True, exist_ok=True)
    pad = int(args.pad * RATE)
    for path in sorted(p for p in source.glob("*") if p.suffix.lower() in AUDIO):
        if path.name in done:
            continue
        print(f"{path.name}: decoding", flush=True)
        x = decode(path)
        lines, db, threshold = segment(x, args.gap, args.min, args.max)
        print(f"  {len(x) / RATE / 60:.1f} min, {len(lines)} lines (speech above {threshold:.0f} dB)", flush=True)
        for n, (a, b) in enumerate(lines, 1):
            lo, hi = max(0, a * HOP - pad), min(len(x), b * HOP + pad)
            cid = f"{path.stem}-{n:04d}"
            sf.write(clip_dir / f"{cid}.wav", x[lo:hi], RATE, subtype="PCM_16")
            peak = float(np.abs(x[lo:hi]).max())
            clips.append({"id": cid, "file": f"clips/{cid}.wav", "source": path.name, "start": round(lo / RATE, 2),
                          "duration": round((hi - lo) / RATE, 2), "peak": round(peak, 3),
                          "clipped": round(float(np.mean(np.abs(x[lo:hi]) > 0.99)), 5),
                          **measures(x, db, a, b)})
        meta.write_text(json.dumps(clips, indent=1, ensure_ascii=False), encoding="utf-8")
    if any("text" not in c for c in clips):
        print(f"transcribing with {args.whisper}", flush=True)
        try:
            transcribe(clips, args.data, args.whisper, args.batch)
        finally:  # keep what was transcribed if it stops partway
            meta.write_text(json.dumps(clips, indent=1, ensure_ascii=False), encoding="utf-8")
    total = sum(c["duration"] for c in clips)
    print(f"{len(clips)} clips, {total / 60:.0f} min, in {meta}")


if __name__ == "__main__":
    main()
