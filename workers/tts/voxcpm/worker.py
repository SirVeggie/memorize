"""VoxCPM2 TTS worker for Memorize. Also runs VoxCPM 1 checkpoints
(VOXCPM_MODEL=openbmb/VoxCPM-0.5B): those have no voice design or style descriptions (instructions and [tags] are
dropped) and clone only from a clip with a transcript.

Streams natively: audio is sent while a sentence is still being generated, so Memorize
passes the whole text in one piece (streaming: native in config.yaml).

Voices: "default" (no reference), plus every .wav in ./voices as a cloned voice.
A .txt file next to a .wav with its exact transcript enables VoxCPM's higher-fidelity cloning (option transcript,
default on; off uses the clip as a reference only).
LoRAs: every <name>.lora folder (a LoRA checkpoint from tools/lora/train.py: lora_weights.safetensors +
lora_config.json) can be picked per request with option lora, with any voice. They are swapped per request.
"instructions" (a voice/style description, e.g. "warm, calm female voice") is prepended as
"(description)", which is how VoxCPM2 does voice design and style control.

Internal API, bound to 127.0.0.1:
  GET  /health      200 once the model is loaded and warmed up
  GET  /voices      {"voices": [...], "default": "default"}
  POST /synthesize  {"chunks": [...], "voice", "speed", "instructions", "options": {...}}
                    -> raw mono int16 PCM, streamed as it is generated; rate in X-Sample-Rate
                    options go to generate_streaming() when it accepts them (cfg_value, inference_timesteps, normalize);
                    lora (a .lora folder's name, "" = none), lora_scale and transcript are the worker's own.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from voxcpm import VoxCPM
from voxcpm.model.voxcpm2 import LoRAConfig, VoxCPM2Model

MODEL_ID = os.environ.get("VOXCPM_MODEL", "openbmb/VoxCPM2")
DEVICE = os.environ.get("VOXCPM_DEVICE", "cuda")
if DEVICE.startswith("cuda") and not torch.cuda.is_available():
    print("[voxcpm] CUDA not available, using CPU", flush=True)
    DEVICE = "cpu"
# torch.compile (needs Triton: triton on Linux, triton-windows on Windows). Without it, generation on a 3090 is
# slower than real time (RTF ~1.6); with it, RTF ~0.66. The first compile takes a few minutes.
OPTIMIZE = os.environ.get("VOXCPM_OPTIMIZE", "1") == "1"
VOICES_DIR = Path(os.environ.get("VOXCPM_VOICES", Path(__file__).with_name("voices")))


@contextlib.contextmanager
def no_random_init():
    """torch.nn.init's initialisers do nothing while the model is built. VoxCPM builds all 2.3B parameters on the CPU
    in fp32 and fills them with random values (~12 s) only for the checkpoint to overwrite every one of them (checked:
    nothing is missing from it). Built this way it takes 0.2 s."""
    names = [n for n in dir(torch.nn.init) if n.endswith("_") and not n.startswith("_")]
    saved = {n: getattr(torch.nn.init, n) for n in names}
    for n in names:
        setattr(torch.nn.init, n, lambda t, *a, **k: t)
    try:
        yield
    finally:
        for n, f in saved.items():
            setattr(torch.nn.init, n, f)


def lora_dirs() -> dict[str, Path]:
    """Voice LoRAs: <name>.lora folders in the voices folder."""
    if not VOICES_DIR.exists() or "VoxCPM2" not in MODEL_ID:
        return {}
    return {p.stem: p for p in sorted(VOICES_DIR.glob("*.lora")) if (p / "lora_config.json").exists()}


def lora_config_of(path: Path) -> dict:
    return json.loads((path / "lora_config.json").read_text(encoding="utf-8"))["lora_config"]


# LoRA layers are built into the model when it loads, shaped by the first LoRA's config (rank, which layers); LoRAs
# trained with another shape are skipped. With none in the voices folder the model is built without them. A voice
# without a LoRA runs with them switched off (scale 0), which costs a little speed.
LORA_SHAPE = None
if lora_dirs():
    LORA_SHAPE = lora_config_of(next(iter(lora_dirs().values())))

started = time.monotonic()
with no_random_init():
    # local_files_only: no Hub check on every load, and no surprise download of a new model version
    model = VoxCPM.from_pretrained(MODEL_ID, load_denoiser=False, optimize=OPTIMIZE, device=DEVICE,
                                   local_files_only=os.environ.get("VOXCPM_OFFLINE", "1") == "1",
                                   lora_config=LoRAConfig(**LORA_SHAPE) if LORA_SHAPE else None)
SAMPLE_RATE = int(model.tts_model.sample_rate)
# VoxCPM 1 (0.5B): no "(description)" styles (it would read them out) and no reference-only clips.
V2 = isinstance(model.tts_model, VoxCPM2Model)
if LORA_SHAPE:
    model.tts_model.set_lora_enabled(False)
# generate/generate_streaming only declare *args/**kwargs, so list the tuning options they accept.
GEN_PARAMS = {"cfg_value", "inference_timesteps", "normalize", "min_len", "max_len",
              "retry_badcase", "retry_badcase_max_times", "retry_badcase_ratio_threshold"}
lock = threading.Lock()


_lora = {"key": None, "scale": 0.0}  # the loaded LoRA (folder, weights' mtime) and the scale it runs at
_lora_warned: set[str] = set()


def use_lora(name: str, scale: float) -> None:
    """Loads LoRA `name` if it isn't loaded, and sets its scale (0 = off; "" or an unknown name = off). Call under the
    lock."""
    path = lora_dirs().get(name) if LORA_SHAPE else None
    if name and path is None and name not in _lora_warned:
        _lora_warned.add(name)
        print(f"[voxcpm] no LoRA '{name}' (voices/{name}.lora); running without one"
              + ("" if LORA_SHAPE or not lora_dirs() else ": the first .lora needs a worker restart"), flush=True)
    if path is not None and lora_config_of(path) != LORA_SHAPE:
        if path.name not in _lora_warned:
            _lora_warned.add(path.name)
            print(f"[voxcpm] {path.name} was trained with other LoRA settings than {next(iter(lora_dirs()))}.lora "
                  f"(rank or layers); restart the worker with only matching LoRAs to use it. Running without it.",
                  flush=True)
        path = None
    if path is None:
        scale = 0.0
    else:
        weights = next((p for p in (path / "lora_weights.safetensors", path / "lora_weights.ckpt") if p.exists()))
        key = (str(path), weights.stat().st_mtime)
        if key != _lora["key"]:
            started = time.monotonic()
            loaded, skipped = model.load_lora(str(path))
            _lora["key"] = key
            print(f"[voxcpm] loaded {path.name} ({len(loaded)} tensors"
                  f"{f', {len(skipped)} skipped' if skipped else ''}) in {time.monotonic() - started:.1f}s", flush=True)
    if scale != _lora["scale"]:
        # The layers' scaling buffer: alpha/r at full strength. Changing it in place doesn't recompile.
        for name, module in model.tts_model.named_modules():
            if hasattr(module, "_base_scaling"):
                module.scaling.fill_(module._base_scaling * scale)
        _lora["scale"] = scale


# VRAM: a new voice raises PyTorch's peak (VAE-encoding its clip, prefilling a longer prompt), and the caching
# allocator keeps those freed blocks reserved, so the worker's VRAM grew with every voice tried. Blocks it holds
# beyond what's in use are given back after a request or a new voice once they grew by SPARE_MB since the last time
# (some always stay, split across blocks still in use). Measured cycling 7 voices: 21 GB used before, ~10.7 GB flat
# after. (The voice caches themselves are on the CPU; torch.compile's CUDA graphs have a pool of their own.)
SPARE_MB = float(os.environ.get("VOXCPM_SPARE_MB", "512"))
_spare_floor = [0]


def release_spare_vram() -> None:
    """Call under the lock."""
    if not DEVICE.startswith("cuda"):
        return
    spare = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    if spare > _spare_floor[0] + SPARE_MB * 2 ** 20:
        torch.cuda.empty_cache()
        _spare_floor[0] = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        print(f"[voxcpm] gave back {(spare - _spare_floor[0]) / 2 ** 30:.2f} GB of cached VRAM; "
              f"{torch.cuda.memory_reserved() / 2 ** 30:.2f} GB reserved", flush=True)


def voice_files() -> dict[str, Path]:
    files = {p.stem: p for p in sorted(VOICES_DIR.glob("*.wav"))} if VOICES_DIR.exists() else {}
    if not V2:  # VoxCPM 1 clones only by continuing a clip, which needs its transcript
        files = {k: p for k, p in files.items() if p.with_suffix(".txt").exists()}
    return files


_warned: set[str] = set()


def transcript_of(path: Path) -> str | None:
    """The clip's transcript, if it has one that ends a sentence. With a transcript VoxCPM continues the clip, so a
    clip that stops mid-sentence makes every take start by finishing that sentence (stray words or sounds)."""
    transcript = path.with_suffix(".txt")
    if not transcript.exists():
        return None
    text = transcript.read_text(encoding="utf-8").strip()
    if text.rstrip("\"'”’)").endswith((".", "!", "?", "…")):
        return text
    if path.name not in _warned:
        _warned.add(path.name)
        print(f"[voxcpm] {transcript.name} doesn't end a sentence; cut {path.name} after a full sentence and match "
              f"the transcript. " + ("Using the clip without it." if V2 else "Using the default voice instead."),
              flush=True)
    return None


_caches: dict[tuple, dict] = {}

# With a transcript the model continues the clip, so a take first copies the pause the speaker would leave after the
# clip's last sentence: 0.5-0.8 s of silence for a slow speaker, generated (and waited for) before the voice starts.
# Padding the continued clip with silence makes that pause already over: measured with a slow clip, the voice then
# starts after ~110 ms instead of ~660 ms, with the same pacing afterwards. 1.8 s was nearly as good; 0 turns it off.
PROMPT_PAD = float(os.environ.get("VOXCPM_PROMPT_PAD", "2.5"))
# A short clip can't take the whole pad: with 2.5 s after a 6.4 s clip (28% silence) the model often went on with the
# silence and never spoke (10 of 18 takes, to the step limit); 1.5 s (19%) and less never did. So the pad is at most
# this share of the clip's length: the full pad from a ~17 s clip up.
PROMPT_PAD_SHARE = 0.15
PADDED_DIR = Path(tempfile.gettempdir()) / "memorize-voxcpm-prompts"


def padded_clip(path: Path) -> Path:
    """The clip with up to PROMPT_PAD seconds of silence after it (see PROMPT_PAD_SHARE), written once per clip
    version."""
    if PROMPT_PAD <= 0:
        return path
    out = PADDED_DIR / f"{path.stem}-{int(path.stat().st_mtime)}-{PROMPT_PAD:g}-{PROMPT_PAD_SHARE:g}.wav"
    if not out.exists():
        x, rate = sf.read(path, dtype="float32")
        pad = min(PROMPT_PAD, PROMPT_PAD_SHARE * len(x) / rate)
        PADDED_DIR.mkdir(parents=True, exist_ok=True)
        sf.write(out, np.concatenate([x, np.zeros((int(pad * rate),) + x.shape[1:], dtype=x.dtype)]), rate)
    return out


def voice_cache(name: str, use_transcript: bool = True) -> dict | None:
    """The encoded prompt for a voice (VoxCPM2's prompt cache), built once per clip and transcript version.
    Clip + transcript: "ref_continuation" (closest clone); clip alone or use_transcript off: "reference"; no clip:
    None. VoxCPM 1 needs the transcript, so it ignores use_transcript."""
    path = voice_files().get(name)
    if path is None:
        return None
    transcript = transcript_of(path) if use_transcript or not V2 else None
    if transcript is None and not V2:
        return None
    txt = path.with_suffix(".txt")
    key = (str(path), path.stat().st_mtime, transcript, txt.stat().st_mtime if txt.exists() else 0)
    if key not in _caches:
        for old in [k for k in _caches if k[0] == key[0]]:
            del _caches[old]
        with lock, torch.inference_mode():
            if not V2:  # continuation only
                _caches[key] = model.tts_model.build_prompt_cache(prompt_text=transcript,
                                                                  prompt_wav_path=str(padded_clip(path)))
            else:
                _caches[key] = model.tts_model.build_prompt_cache(
                    reference_wav_path=str(path),
                    **({"prompt_wav_path": str(padded_clip(path)), "prompt_text": transcript} if transcript else {}))
            release_spare_vram()
    return _caches[key]


# [tag] -> a style description in parentheses (VoxCPM2's way to set the delivery), from the tag to the next tag.
# Any words work, e.g. [whispering], [sad], [warm, teasing, a little smug]. [normal] goes back to the request's own
# instructions. Kokoro's pronunciation links like [word](/ipa/) are left alone.
TAG = re.compile(r"\[([^\[\]()]{1,300})\](?!\()")

# VoxCPM2's own non-verbal tags (its cookbook's spelling, which works most reliably): passed to the model as they are,
# not turned into a style. Keep in step with the voxcpm2 soundTags in config.yaml.
SOUNDS = {"laughing": "[laughing]", "laugh": "[laughing]", "sigh": "[sigh]", "uhm": "[Uhm]", "shh": "[Shh]"}


def sound_tags(text: str) -> str:
    """Sound tags in their model spelling: [uhm] -> [Uhm], [laugh] -> [laughing]."""
    return TAG.sub(lambda m: SOUNDS.get(" ".join(m.group(1).split()).lower(), m.group(0)), text)


def styled_segments(text: str, base_style: str, tags: bool = True) -> list[tuple[str, str]]:
    """(style, text) pieces of a chunk, split where a tag changes the style. tags=False keeps [..] as text.
    Sound tags stay in the text either way."""
    text = sound_tags(text)
    if not tags:
        text = " ".join(text.split())
        return [(base_style, text)] if text else []
    out: list[tuple[str, str]] = []
    style = base_style
    pos = 0
    for m in TAG.finditer(text):
        if m.group(0) in SOUNDS.values():
            continue
        before = " ".join(text[pos:m.start()].split())
        if before:
            out.append((style, before))
        tag = " ".join(m.group(1).split()).lower()
        style = base_style if tag == "normal" else (f"{base_style}, {tag}" if base_style else tag)
        pos = m.end()
    rest = " ".join(text[pos:].split())
    if rest:
        out.append((style, rest))
    return out


STYLED_PROMPTS = ("clip", "previous", "full", "context")


def piece_prompt(base: dict | None, prev: tuple[str, torch.Tensor] | None, style: str, text: str,
                 chain: bool, styled_prompt: str) -> tuple[dict | None, str]:
    """The prompt cache and target text for one piece of a reply.

    chain: continue from the previous piece's audio (VoxCPM2's merge_prompt_cache), so the voice and intonation
      carry on across pieces instead of restarting from the clip.
    A style must lead the whole text the model sees (prompt text + target): VoxCPM2 reads a description only at the
    very start of its text, and speaks it when it sits in the middle. How a styled piece is prompted (styled_prompt):
      clip      the clip as reference only, style before the target text. The style works fully; no continuation,
                so the voice shifts most at a tag.
      context   (default) the clip and the previous piece both as reference audio, no continuation. The style
                mostly works; the recent audio halves the shift.
      previous  the clip as reference, continuing from the previous piece, style before that piece's text. The
                smoothest, but measured: any continuation sets the delivery, so the style hardly shows.
      full      the clip + transcript (+ previous piece), style before it all. The style is mostly ignored.
    """
    reference = {"ref_audio_feat": base["ref_audio_feat"], "mode": "reference"} \
        if base is not None and "ref_audio_feat" in base else None
    if not style:
        cache = base
        if chain and prev is not None:
            cache = model.tts_model.merge_prompt_cache(base, prev[0], prev[1])
        return cache, text
    if styled_prompt == "full":
        cache = model.tts_model.merge_prompt_cache(base, prev[0], prev[1]) if chain and prev is not None else base
    elif styled_prompt == "previous" and chain and prev is not None:
        cache = model.tts_model.merge_prompt_cache(reference, prev[0], prev[1])
    elif styled_prompt == "context" and chain and prev is not None and reference is not None:
        # The clip and the previous piece both as reference audio ("this is the voice"), no continuation: the
        # style works as in clip mode, and the recent audio anchors the voice.
        return {"ref_audio_feat": torch.cat([reference["ref_audio_feat"], prev[1]], dim=0), "mode": "reference"}, \
            f"({style}){text}"
    else:
        return reference, f"({style}){text}"
    if cache is not None and cache.get("mode") in ("continuation", "ref_continuation"):
        return {**cache, "prompt_text": f"({style})" + cache["prompt_text"]}, text
    return cache, f"({style}){text}"


# Leading silence: takes often open with 0.2-1.4 s of near silence (more with a slow-paced clip). It is cut while
# streaming, so speech is heard sooner: the first piece of a reply keeps LEAD_FIRST s before the voice starts; later
# pieces get a measured pause instead (see join_pause). Silence is anything below SILENCE_DB.
SILENCE_DB = float(os.environ.get("VOXCPM_SILENCE_DB", "-45"))
LEAD_FIRST = 0.05
_silence = 10 ** (SILENCE_DB / 20)

# Joins between pieces (at a tag change, or between the requests of a streamed reply): both sides are trimmed and a
# pause of the voice's own length is put in, so the pacing doesn't jump. The model's sentence pauses differ a lot
# per voice (it copies the clip's pacing: ~1.1 s for a slow clip), so they are learned from its own output.
DEFAULT_PAUSE = 0.7
MIN_SENTENCE_PAUSE = 0.25  # shorter silences inside a piece are word or comma gaps, not sentence pauses
_voice_pause: dict[str, float] = {}


def sentence_pause(voice: str) -> float:
    return _voice_pause.get(voice, DEFAULT_PAUSE)


def learn_pause(voice: str, pauses: list[float]) -> None:
    long = [p for p in pauses if p >= MIN_SENTENCE_PAUSE]
    if long:
        m = min(float(np.median(long)), 1.6)
        _voice_pause[voice] = m if voice not in _voice_pause else 0.7 * _voice_pause[voice] + 0.3 * m


def join_pause(before: str, voice: str) -> float:
    """The pause after `before` (the text that was just spoken), from its last punctuation."""
    t = before.rstrip().rstrip("\"'”’)]")
    if t.endswith((".", "!", "?", "…")):
        return sentence_pause(voice)
    if t.endswith((",", ";", ":", "—", "–", "-")):
        return 0.45 * sentence_pause(voice)
    return 0.12  # a tag in the middle of a clause


def silence(seconds: float) -> bytes:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype="<i2").tobytes()
DUMP_DIR = os.environ.get("VOXCPM_DUMP_DIR")  # testing: write every piece as a numbered wav here


# Stalls: now and then (more often with tags) a generation turns into silence partway and doesn't recover. Silence
# after the voice is held back until speech resumes (generation runs ahead of playback, so this costs nothing
# audible); MAX_SILENCE seconds of it, or of silence before the voice ever starts, ends the piece there.
MAX_SILENCE = float(os.environ.get("VOXCPM_MAX_SILENCE", "3.0"))
TAIL_KEEP = 0.3  # trailing silence kept at the end of a reply


def is_loud(x: np.ndarray, hop: int) -> bool:
    n = len(x) // hop
    if n == 0:
        return bool(np.sqrt(np.mean(x ** 2)) > _silence)
    return bool((np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1)) > _silence).any())


def pauses_in(x: np.ndarray) -> list[float]:
    """Lengths of the silences between speech in x, in seconds (10 ms frames)."""
    hop = SAMPLE_RATE // 100
    n = len(x) // hop
    if not n:
        return []
    loud = np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1)) > _silence
    out, run, started = [], 0, False
    for v in loud:
        if v:
            if started and run:
                out.append(run / 100)
            run, started = 0, True
        else:
            run += 1
    return out


def generate(text: str, cache: dict | None, options: dict, lead: float | None, out: list,
             tail: float = TAIL_KEEP, pauses: list | None = None):
    """Streams one piece as int16 PCM, trimming its leading silence (lead: seconds to keep, None = all) and its
    trailing silence (tail: seconds to keep), and cutting it off if it stalls into silence. Appends the piece's
    generated audio features to `out` (for chaining the next piece) and its inner pauses to `pauses`.
    Returns True if the piece stalled and was cut."""
    kwargs = {k: v for k, v in options.items() if k in GEN_PARAMS and k != "normalize"}
    text = re.sub(r"\s+", " ", text)
    if options.get("normalize"):
        if model.text_normalizer is None:
            from voxcpm.utils.text_normalize import TextNormalizer

            model.text_normalizer = TextNormalizer()
        text = model.text_normalizer.normalize(text)
    hop = SAMPLE_RATE // 100  # 10 ms frames for the silence check
    max_gap = int(MAX_SILENCE * SAMPLE_RATE)
    held = np.zeros(0, dtype=np.float32)  # audio before the voice starts
    gap: list[np.ndarray] = []  # silence after the voice, held until speech resumes
    gap_len = spoken = 0
    stalled = False
    pcm: list[np.ndarray] = []

    def emit(x: np.ndarray) -> bytes:
        pcm.append(x)
        return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()

    with lock, torch.inference_mode():
        if LORA_SHAPE:  # per piece: another request may have switched it in between
            use_lora(str(options.get("lora") or ""), float(options.get("lora_scale", 1.0)))
        result = model.tts_model._generate_with_prompt_cache(target_text=text, prompt_cache=cache, streaming=True,
                                                             **{"retry_badcase": False, **kwargs})
        try:
            for wav, _, feats in result:
                out.append(feats[-1].squeeze(0).float().cpu())  # this step's features (1, patch, dim)
                chunk = wav.squeeze(0).numpy().astype(np.float32).reshape(-1)
                if not chunk.size:
                    continue
                if held is not None:  # the voice hasn't started yet
                    held = np.concatenate([held, chunk])
                    n = len(held) // hop
                    loud = np.nonzero(np.sqrt(np.mean(held[: n * hop].reshape(n, hop) ** 2, axis=1)) > _silence)[0]
                    if not len(loud):
                        if len(held) > max_gap:
                            stalled = True
                            break
                        continue  # still silent: hold it back
                    keep = int((lead if lead is not None else len(held) / SAMPLE_RATE) * SAMPLE_RATE)
                    chunk, held = held[max(0, loud[0] * hop - keep):], None
                elif not is_loud(chunk, hop):
                    gap.append(chunk)
                    gap_len += len(chunk)
                    if gap_len > max_gap:
                        stalled = True
                        break
                    continue
                if gap:  # speech resumed: the silence was a pause
                    chunk = np.concatenate([*gap, chunk])
                    gap, gap_len = [], 0
                spoken += len(chunk)
                yield emit(chunk)
        finally:
            result.close()
    if stalled:
        print(f"[voxcpm] stalled into silence after {spoken / SAMPLE_RATE:.1f}s of audio; cut the piece: "
              f"{text[:80]!r}", flush=True)
    elif gap and tail > 0:  # trailing silence: keep a short pause
        yield emit(np.concatenate(gap)[: int(tail * SAMPLE_RATE)])
    if pcm:
        whole = np.concatenate(pcm)
        if pauses is not None and not stalled:
            pauses.extend(pauses_in(whole))
        if DUMP_DIR:
            dump(whole, text)
    return stalled


def dump(x: np.ndarray, text: str) -> None:
    import wave

    d = Path(DUMP_DIR)
    d.mkdir(parents=True, exist_ok=True)
    n = len(list(d.glob("*.wav")))
    with wave.open(str(d / f"{n:03d}.wav"), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SAMPLE_RATE)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    (d / f"{n:03d}.txt").write_text(text, encoding="utf-8")


def flag(options: dict, name: str, default: bool) -> bool:
    value = options.get(name, default)
    return value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")


for _ in generate("Ready when you are.", None, {}, LEAD_FIRST, []):
    pass
print(f"[voxcpm] loaded on {DEVICE} in {time.monotonic() - started:.1f}s, {SAMPLE_RATE} Hz, "
      f"optimize={OPTIMIZE}, {len(voice_files())} cloned voices"
      + (f", LoRAs: {', '.join(lora_dirs())} (r={LORA_SHAPE['r']})" if LORA_SHAPE else ""), flush=True)

app = FastAPI(title="VoxCPM worker")


class SynthRequest(BaseModel):
    chunks: list[str]
    voice: str | None = None
    speed: float = 1.0  # not supported; ignored (describe the pace in instructions instead)
    instructions: str | None = None
    options: dict = {}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": MODEL_ID, "device": DEVICE, "sample_rate": SAMPLE_RATE}


@app.get("/voices")
def voices() -> dict:
    return {"voices": ["default", *voice_files()], "default": "default", "loras": list(lora_dirs())}


@app.post("/synthesize")
def synthesize(req: SynthRequest) -> StreamingResponse:
    base = voice_cache(req.voice or "default", flag(req.options, "transcript", True))  # unknown names: default voice
    style = (req.instructions or "").strip().strip("()") if V2 else ""
    # Options: tags (default on) turns [tag] into a style (off: the model reads the brackets itself); chain (default
    # on) continues each piece from the previous one; styled_prompt picks how styled pieces are prompted (see
    # piece_prompt).
    tags = flag(req.options, "tags", True)
    if V2:
        segments = [s for chunk in req.chunks for s in styled_segments(chunk, style, tags)]
    else:  # no styles: drop the tags, else it reads them out
        segments = [s for chunk in req.chunks for s in styled_segments(TAG.sub(" ", chunk), "", False)]
    chain = flag(req.options, "chain", True)
    styled_prompt = str(req.options.get("styled_prompt", "context"))
    if styled_prompt not in STYLED_PROMPTS:
        raise HTTPException(400, f"styled_prompt must be one of {', '.join(STYLED_PROMPTS)}")

    voice = req.voice or "default"
    # "after": the text spoken just before this request (Memorize sends it for the later sentences of a streamed
    # reply), so this request starts with the right pause instead of rushing in.
    after = str(req.options.get("after") or "").strip()

    def body():
        prev = None
        if after:
            yield silence(join_pause(after, voice))
        for i, (seg_style, seg) in enumerate(segments):
            last = i == len(segments) - 1
            cache, target = piece_prompt(base, prev, seg_style, seg, chain, styled_prompt)
            feats: list = []
            pauses: list = []
            stalled = yield from generate(target, cache, req.options, LEAD_FIRST if i == 0 and not after else 0.0,
                                          feats, TAIL_KEEP if last else 0.0, pauses)
            learn_pause(voice, pauses)
            # A stalled piece ends in silence (and may have skipped words): don't continue the next piece from it.
            prev = (seg, torch.cat(feats, dim=0)) if feats and not stalled else None
            if not last:  # a join at a tag change: the voice's own pause for what was just said
                yield silence(join_pause(seg, voice))
        with lock:
            release_spare_vram()

    return StreamingResponse(body(), media_type="application/octet-stream", headers={"X-Sample-Rate": str(SAMPLE_RATE)})


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "1243")), log_level="warning")
