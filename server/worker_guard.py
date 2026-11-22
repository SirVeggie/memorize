"""Runs one Memorize worker in its systemd user service (machine.spawn_service) and stops it once Memorize has been
gone for a while: when the heartbeat file Memorize touches every 10 s is older than the grace period. So a worker
outlives a Memorize restart, to be adopted again (core.adopt_workers), but nothing orphaned holds VRAM for long.

Run:  python worker_guard.py <spec.json>    {cmd, cwd, env, heartbeat, grace}; stdlib only
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time


def main() -> int:
    with open(sys.argv[1], encoding="utf-8") as f:
        spec = json.load(f)
    child = subprocess.Popen(spec["cmd"], cwd=spec["cwd"], env=spec["env"])
    # Stopping the unit signals every process in it, the worker too; the guard just waits for it.
    signal.signal(signal.SIGTERM, lambda *_: child.terminate())
    signal.signal(signal.SIGINT, lambda *_: child.terminate())
    while True:
        try:
            code = child.wait(5)
            return code if code >= 0 else 128 - code
        except subprocess.TimeoutExpired:
            pass
        try:
            age = time.time() - os.stat(spec["heartbeat"]).st_mtime
        except OSError:
            age = float("inf")
        if age > spec["grace"]:
            print(f"[worker_guard] no word from Memorize for {age:.0f}s, stopping the worker", flush=True)
            child.terminate()
            try:
                child.wait(10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            return 0


if __name__ == "__main__":
    sys.exit(main())
