"""VRAM reservations: room on the card kept for a program outside Memorize (Sunshine's encoder, a game, another model
server). A reservation has a priority (its key's `vram` admin level: low, high or max) and takes part in scheduling like
a loaded model: it may unload models and lower reservations when it's made, and a higher-priority load may take it back
later, first by its `release` method, then, after `grace_s`, by its `kill` method.

The room it keeps shrinks as its program (`pid`, with its children) grows on the card, so VRAM isn't counted twice, and
it ends when that program exits. Reservations are kept in state/reservations.json across restarts."""
from __future__ import annotations

import asyncio
import contextlib
import json
import signal
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import HTTPException

from machine import process_tree, psutil

LEVELS = ("low", "high", "max")  # auth.ADMIN_LEVELS["vram"] without "none"
SIGNALS = {"TERM", "KILL", "INT", "HUP", "USR1", "USR2"}
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def clean_method(value: Any, what: str, pid: int | None) -> dict[str, Any] | None:
    """A release or kill method: {"url"} (a POST to a local address), {"command": [argv]}, {"signal": "TERM"} (sent to
    `pid`), or, for release only, {"drop": true} (the reservation just ends; what the program uses stays in use)."""
    if value is None:
        return None
    if not isinstance(value, dict) or len(value) != 1:
        raise HTTPException(400, f"{what} must be one of {{\"url\"}}, {{\"command\"}}, {{\"signal\"}}"
                                 + (", {\"drop\": true}" if what == "release" else ""))
    kind, arg = next(iter(value.items()))
    if kind == "url":
        if not isinstance(arg, str) or urlparse(arg).scheme not in ("http", "https") or urlparse(arg).hostname not in LOCAL_HOSTS:
            raise HTTPException(400, f"{what}.url must be an http(s) URL on this machine")
    elif kind == "command":
        if not isinstance(arg, list) or not arg or not all(isinstance(a, str) for a in arg):
            raise HTTPException(400, f"{what}.command must be a list of strings (the program and its arguments)")
    elif kind == "signal":
        if pid is None:
            raise HTTPException(400, f"{what}.signal needs the reservation's pid")
        if arg not in SIGNALS or (sys.platform == "win32" and arg not in ("TERM", "KILL")):
            raise HTTPException(400, f"{what}.signal must be one of {', '.join(sorted(SIGNALS))}")
    elif kind == "drop" and what == "release" and arg is True:
        pass
    else:
        raise HTTPException(400, f"unknown {what} method '{kind}'")
    return {kind: arg}


@dataclass
class Reservation:
    name: str
    size: int  # bytes kept for the program
    level: str  # low / high / max
    key: str | None  # the key that made it (None: the web UI)
    pid: int | None = None
    started: float | None = None  # the pid's create time, so a reused pid isn't taken for it
    base: int = 0  # the program's VRAM when the reservation was made; what it adds past this comes out of the room
    release: dict[str, Any] | None = None
    kill: dict[str, Any] | None = None
    grace_s: float = 15.0
    since: float = field(default_factory=time.time)
    state: str = "held"  # held / releasing / killing

    def __post_init__(self) -> None:
        self.gone = asyncio.Event()  # set when it ends, for whoever waits on a release

    def alive(self) -> bool:
        """Its program still runs (always true without a pid)."""
        if self.pid is None or psutil is None:
            return True
        try:
            p = psutil.Process(self.pid)
            return p.is_running() and (self.started is None or abs(p.create_time() - self.started) < 1)
        except psutil.Error:
            return False

    def usage(self, per_pid: dict[int, int]) -> int:
        return sum(per_pid.get(p, 0) for p in process_tree(self.pid)) if self.pid is not None else 0

    def growth(self, per_pid: dict[int, int]) -> int:
        return max(0, self.usage(per_pid) - self.base)

    def room(self, per_pid: dict[int, int]) -> int:
        """What's still kept free for it: the size less what the program has taken since."""
        return 0 if self.state == "killing" else max(0, self.size - self.growth(per_pid))

    def frees(self, per_pid: dict[int, int]) -> int:
        """What taking it back would free: its room, and what its program took under it unless it's only dropped."""
        dropped = self.release == {"drop": True} and not self.kill
        return self.room(per_pid) + (0 if dropped else min(self.size, self.growth(per_pid)))

    def public(self, per_pid: dict[int, int], priority: int) -> dict[str, Any]:
        return {"name": self.name, "gb": round(self.size / 2**30, 2), "size": self.size, "level": self.level,
                "priority": priority, "key": self.key, "pid": self.pid, "since": self.since, "state": self.state,
                "room": self.room(per_pid), "used": self.growth(per_pid), "grace_s": self.grace_s,
                "release": next(iter(self.release), None) if self.release else None,
                "kill": next(iter(self.kill), None) if self.kill else None}


class Reservations:
    def __init__(self, path: Path, log) -> None:
        self.path = path
        self.log = log
        self.items: dict[str, Reservation] = {}
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = []
        for item in saved:
            with contextlib.suppress(TypeError):
                r = Reservation(**{k: v for k, v in item.items() if k != "state"})
                if r.alive():
                    self.items[r.name] = r
        if len(self.items) != len(saved):
            self.save()

    def save(self) -> None:
        data = [{k: v for k, v in asdict(r).items() if k != "state"} for r in self.items.values()]
        tmp = self.path.with_suffix(".tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    def put(self, r: Reservation) -> None:
        old = self.items.get(r.name)
        if old is not None and old is not r:
            old.gone.set()
        self.items[r.name] = r
        self.save()

    def drop(self, name: str, why: str) -> Reservation | None:
        r = self.items.pop(name, None)
        if r is not None:
            r.gone.set()
            self.save()
            self.log(f"VRAM reservation {name} ended: {why}")
        return r

    def room(self, per_pid: dict[int, int], skip: str | None = None) -> int:
        return sum(r.room(per_pid) for r in self.items.values() if r.name != skip)

    def reap(self) -> None:
        """End the reservations whose program has exited."""
        for r in [r for r in self.items.values() if not r.alive()]:
            self.drop(r.name, f"its program (pid {r.pid}) exited")


async def run_method(r: Reservation, method: dict[str, Any], action: str, reason: str, log) -> None:
    """Carry out a release or kill method. Doesn't wait for the program; the caller watches for it."""
    kind, arg = next(iter(method.items()))
    try:
        if kind == "url":
            async with httpx.AsyncClient(timeout=10) as c:
                await c.post(arg, json={"name": r.name, "action": action, "reason": reason})
        elif kind == "command":
            proc = await asyncio.create_subprocess_exec(*arg, stdin=asyncio.subprocess.DEVNULL,
                                                        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(proc.wait(), 30)
        elif kind == "signal" and r.pid is not None and r.alive() and psutil is not None:
            p = psutil.Process(r.pid)
            if arg == "KILL":
                for child in p.children(recursive=True):
                    with contextlib.suppress(psutil.Error):
                        child.kill()
                p.kill()
            elif arg == "TERM":
                p.terminate()
            else:
                p.send_signal(getattr(signal, f"SIG{arg}"))
    except Exception as e:  # a method that fails is followed by the next step (kill, or dropping the reservation)
        log(f"VRAM reservation {r.name}: {action} by {kind} failed: {e!r}")
