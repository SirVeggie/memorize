"""Create (or update) every venv Memorize needs, on Windows or Linux, from the requirements files in git.

    python tools/setup.py                  # all of them
    python tools/setup.py kokoro zonos3    # only these (names below)
    python tools/setup.py --fresh kokoro   # delete the venv first
    python tools/setup.py --dry-run        # print the commands

Needs uv (https://docs.astral.sh/uv/; pacman -S uv), which also fetches the Python versions. The PyTorch workers use
the CUDA 12.4 wheels (requirements.txt's extra index), which exist for both systems. Not covered: building
llama.cpp, llama.cpp-omni (workers/tts/voxcpm-gguf/worker.py) and the Zonos C++ server (workers/tts/zonos3/build-cuda.*),
and embedding servers, which have their own.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = sys.platform == "win32"
ZONOS_REPO = "https://github.com/Zyphra/ZONOS3-Mini.git"
ZONOS_COMMIT = "96d9e0e"  # the one Memorize's adapter was written against

# name: (folder, Python version)
VENVS = {
    "memorize": (".", "3.10"),  # the server, and the Qwen3-ASR worker
    "lavasr": ("workers/post/lavasr", "3.10"),
    "moonshine": ("workers/stt/moonshine", "3.10"),
    "kokoro": ("workers/tts/kokoro", "3.10"),
    "voxcpm": ("workers/tts/voxcpm", "3.10"),
    "voxcpm-gguf": ("workers/tts/voxcpm-gguf", "3.12"),  # only a front for llama.cpp-omni
    "zonos3": ("workers/tts/zonos3", "3.12"),
}


def run(cmd: list[str], dry: bool, cwd: Path = ROOT) -> None:
    print("+", " ".join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, cwd=cwd, check=True)


def python_of(folder: Path) -> Path:
    return folder / ".venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")


def setup(name: str, fresh: bool, dry: bool) -> None:
    rel, version = VENVS[name]
    folder = (ROOT / rel).resolve()
    print(f"\n== {name} ({rel}, Python {version})", flush=True)
    if name == "zonos3" and not (folder / "repo").exists():
        run(["git", "clone", ZONOS_REPO, "repo"], dry, folder)
        run(["git", "-C", "repo", "checkout", ZONOS_COMMIT], dry, folder)
    if fresh and (folder / ".venv").exists():
        print(f"+ delete {folder / '.venv'}")
        if not dry:
            shutil.rmtree(folder / ".venv")
    if not python_of(folder).exists():
        run(["uv", "venv", "--python", version, ".venv"], dry, folder)
    cmd = ["uv", "pip", "install", "--python", str(python_of(folder)), "-r", "requirements.txt",
           # torch's +cu124 builds are only on the extra index; let uv pick from both indexes
           "--index-strategy", "unsafe-best-match"]
    if (folder / "constraints.txt").exists():
        cmd += ["-c", "constraints.txt"]
    if (folder / "overrides.txt").exists():
        cmd += ["--override", "overrides.txt"]
    run(cmd, dry, folder)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", metavar="name", help=", ".join(VENVS))
    ap.add_argument("--fresh", action="store_true", help="delete each venv first")
    ap.add_argument("--dry-run", action="store_true", help="only print the commands")
    args = ap.parse_args()
    unknown = [n for n in args.names if n not in VENVS]
    if unknown:
        ap.error(f"unknown venv {', '.join(unknown)}; use {', '.join(VENVS)}")
    if not args.dry_run and shutil.which("uv") is None:
        sys.exit("uv is not on PATH: install it first (pacman -S uv, or https://docs.astral.sh/uv/)")
    failed = []
    for name in args.names or VENVS:
        try:
            setup(name, args.fresh, args.dry_run)
        except subprocess.CalledProcessError as e:
            print(f"!! {name} failed: {e}", flush=True)
            failed.append(name)
    print("\nfailed: " + ", ".join(failed) if failed else "\nall done")
    if not WINDOWS and not args.names:
        print("Next: build the Zonos server (workers/tts/zonos3/build-cuda.sh), Kokoro needs espeak-ng (pacman -S espeak-ng).")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
