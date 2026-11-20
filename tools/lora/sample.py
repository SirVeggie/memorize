"""Renders the same test lines with every checkpoint of a LoRA run, to pick the best one by ear.

    python tools/lora/sample.py <data dir> [--name run1] [--ref clip.wav] [--steps 200,400] [--text "..."]

Writes <data dir>/runs/<name>/samples/<checkpoint>/<n>-lora.wav (LoRA alone, no reference clip) and, with --ref,
<n>-ref.wav (LoRA plus that clip as the voice reference), plus base/ (no LoRA, with --ref) to compare against
zero-shot cloning. picker.py's Samples view (http://127.0.0.1:6381/samples) plays them side by side.
Needs ~8 GB of VRAM; stop training first.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

# Plain lines (does it sound like her, and read the text right?) and her range (laughs, sighs, anger, whispers).
LINES = [
    "Well, look who finally decided to show up. I was starting to think you'd gotten yourself lost.",
    "[laughing] Oh, you can't be serious. That is the worst plan I have ever heard.",
    "[sigh] Fine. But if this goes wrong, I'm blaming you.",
    "Get away from me! I won't let you hurt anyone else, do you hear me?",
    "Quiet... someone's coming. Stay behind me and don't make a sound.",
    "The meeting moved to Thursday at three, so please send the updated report before noon.",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--name", default="run1")
    ap.add_argument("--ref", type=Path, help="a clean clip of the voice, used as the reference")
    ap.add_argument("--steps", help="only these checkpoint steps, comma-separated")
    ap.add_argument("--text", action="append", help="lines to say instead of the built-in ones")
    ap.add_argument("--cfg", type=float, default=2.0)
    args = ap.parse_args()

    from voxcpm import VoxCPM
    from voxcpm.model.voxcpm2 import LoRAConfig

    run = args.data / "runs" / args.name
    checkpoints = sorted(p for p in run.glob("step_*") if (p / "lora_config.json").exists())
    if args.steps:
        wanted = {int(s) for s in args.steps.split(",")}
        checkpoints = [p for p in checkpoints if int(p.name[5:]) in wanted]
    if not checkpoints:
        sys.exit(f"no checkpoints in {run}")
    info = json.loads((checkpoints[0] / "lora_config.json").read_text(encoding="utf-8"))
    model = VoxCPM.from_pretrained(info["base_model"], load_denoiser=False, optimize=False,
                                   lora_config=LoRAConfig(**info["lora_config"]))
    lines = args.text or LINES
    out = run / "samples"
    out.mkdir(parents=True, exist_ok=True)
    (out / "lines.json").write_text(json.dumps(lines, indent=1, ensure_ascii=False), encoding="utf-8")

    def render(folder: Path, suffix: str, ref: Path | None) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for n, text in enumerate(lines, 1):
            wav = model.generate(text=text, reference_wav_path=str(ref) if ref else None, cfg_value=args.cfg)
            sf.write(folder / f"{n}-{suffix}.wav", np.asarray(wav, dtype=np.float32), model.tts_model.sample_rate)
        print(f"  {folder.name}: {suffix}", flush=True)

    if args.ref:
        model.unload_lora()
        model.set_lora_enabled(False)
        render(out / "base", "ref", args.ref)
    model.set_lora_enabled(True)
    for ckpt in checkpoints:
        model.load_lora(str(ckpt))
        render(out / ckpt.name, "lora", None)
        if args.ref:
            render(out / ckpt.name, "ref", args.ref)
    print(f"samples in {out}")


if __name__ == "__main__":
    main()
