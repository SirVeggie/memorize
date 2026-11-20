"""Trains a VoxCPM2 voice LoRA from the picker's train.jsonl, with VoxCPM's own trainer (vendor/, from VoxCPM 2.0.3).

    python tools/lora/train.py <data dir> [--name run1] [--steps 600] [--batch 4] ...

Run it with the VoxCPM worker's venv. It needs ~21 GB of VRAM at batch 4 (batch 8 spills past the 3090's 24 GB into
system RAM, which is slow and can stall the PC), so unload VoxCPM2 (and anything else on the GPU) in Memorize first;
it refuses to start with less than --min-free GB free. Checkpoints go to
<data dir>/runs/<name>/step_NNNNNNN/ (lora_weights.safetensors + lora_config.json) every --save-every steps; the
best one is often not the last, so render them with sample.py and listen. Running the same --name again resumes
from its latest checkpoint, on the data it started with; a higher --steps carries on past the old end (the learning
rate follows the cosine for the new total). Ctrl+C saves a checkpoint before it stops.

If it runs out of memory: --batch 2 --grad-accum 4 (same effective batch), or --tokens 4096.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def snapshot(data: Path, run: Path) -> Path:
    """The run's own copy of train.jsonl, with the joined clips from train/ beside it, so a new export while it trains
    (which rewrites train/) doesn't pull files from under it. A resumed run keeps the copy it started with."""
    manifest = run / "data" / "train.jsonl"
    if manifest.exists():
        return manifest
    manifest.parent.mkdir(exist_ok=True)
    joined = (data / "train").resolve()
    rows = []
    for line in (data / "train.jsonl").open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        for key in ("audio", "ref_audio"):
            if row.get(key) and Path(row[key]).resolve().parent == joined:
                dest = manifest.parent / Path(row[key]).name
                shutil.copyfile(row[key], dest)
                row[key] = str(dest)
        rows.append(json.dumps(row, ensure_ascii=False))
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--name", default="run1")
    ap.add_argument("--steps", type=int, default=600, help="optimizer steps (each one batch x grad-accum rows)")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=8192, help="max_batch_tokens: longer rows are left out")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--no-lm", action="store_true", help="LoRA on the DiT only")
    ap.add_argument("--no-dit", action="store_true", help="LoRA on the LM only")
    ap.add_argument("--workers", type=int, default=2, help="data loader processes")
    ap.add_argument("--model", default="openbmb/VoxCPM2")
    ap.add_argument("--min-free", type=float, default=20.0, help="GB of free VRAM needed to start")
    args = ap.parse_args()

    import torch
    from huggingface_hub import snapshot_download

    if not (args.data / "train.jsonl").exists():
        sys.exit(f"{args.data / 'train.jsonl'} is missing: pick clips with picker.py and export first")
    free = torch.cuda.mem_get_info()[0] / 2**30
    if free < args.min_free:
        sys.exit(f"only {free:.1f} GB of VRAM free, {args.min_free:g} needed: unload VoxCPM2 and the other GPU models "
                 f"in Memorize (http://localhost:6366/ui, Models) first, or lower --batch / --min-free")
    run = (args.data / "runs" / args.name).resolve()
    run.mkdir(parents=True, exist_ok=True)
    manifest = snapshot(args.data, run)
    rows = sum(1 for line in manifest.open(encoding="utf-8") if line.strip())
    per_step = args.batch * args.grad_accum
    config = {
        "pretrained_path": snapshot_download(args.model, local_files_only=True),
        "train_manifest": str(manifest),
        "val_manifest": "",
        "sample_rate": 16000,
        "out_sample_rate": 48000,
        "batch_size": args.batch,
        "grad_accum_steps": args.grad_accum,
        "num_workers": args.workers,
        "num_iters": args.steps,
        "max_steps": args.steps,
        "log_interval": 10,
        "valid_interval": 10**9,
        "save_interval": args.save_every,
        "learning_rate": args.lr,
        "weight_decay": 0.01,
        "warmup_steps": args.warmup,
        "max_batch_tokens": args.tokens,
        "max_grad_norm": 1.0,
        "save_path": str(run),
        "tensorboard": str(run / "logs"),
        "lambdas": {"loss/diff": 1.0, "loss/stop": 1.0},
        "lora": {"enable_lm": not args.no_lm, "enable_dit": not args.no_dit, "enable_proj": False,
                 "r": args.rank, "alpha": args.alpha, "dropout": 0.0},
    }
    # argbind reads YAML; JSON is valid YAML
    (run / "config.yaml").write_text(json.dumps(config, indent=1), encoding="utf-8")
    print(f"{rows} rows, {per_step} per step: {args.steps} steps is {args.steps * per_step / max(rows, 1):.1f} epochs; "
          f"{free:.1f} GB free; checkpoints in {run}", flush=True)
    sys.exit(subprocess.call([sys.executable, str(HERE / "vendor" / "train_voxcpm_finetune.py"),
                              "--config_path", str(run / "config.yaml")]))


if __name__ == "__main__":
    main()
