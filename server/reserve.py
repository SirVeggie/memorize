"""VRAM reservations: room on the card kept for a program outside Memorize (Sunshine's encoder, a game, another model
server). A reservation has a priority (its key's `vram` admin level: low, high or max) and takes part in scheduling like
a loaded model: it may unload models and lower reservations when it's made, and a higher-priority load may take it back
later, first by its `release` method, then, after `grace_s`, by its `kill` method.

Its program's VRAM is measured from its `usage` source (pids, a process name or a url; else its pid and children), so
it isn't counted twice: a fixed reservation's room shrinks as the program grows into it, and a dynamic one is the
program's use plus headroom (at least `initial` while it starts). It ends when that program exits. Reservations are
kept in state/reservations.json across restarts."""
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


def clean_usage(value: Any) -> dict[str, Any] | None:
    """How to measure the program's VRAM: {"pids": [..]} (each with its children), {"process": "name"} (every process
    of that name, found again each time, so a restart or a process outside the caller's tree counts), or {"url"} (a
    local GET answering {"vram": bytes} or {"vram_gb"}). None: the reservation's pid and its children."""
    if value is None:
        return None
    if not isinstance(value, dict) or len(value) != 1:
        raise HTTPException(400, 'usage must be one of {"pids"}, {"process"}, {"url"}')
    kind, arg = next(iter(value.items()))
    if kind == "pids":
        if not isinstance(arg, list) or not arg or not all(isinstance(p, int) for p in arg):
            raise HTTPException(400, "usage.pids must be a list of process ids")
        if psutil is not None and not any(psutil.pid_exists(p) for p in arg):
            raise HTTPException(400, "none of usage.pids runs")
    elif kind == "process":
        if not isinstance(arg, str) or not arg:
            raise HTTPException(400, "usage.process must be a process name")
    elif kind == "url":
        if not isinstance(arg, str) or urlparse(arg).scheme not in ("http", "https") or urlparse(arg).hostname not in LOCAL_HOSTS:
            raise HTTPException(400, "usage.url must be an http(s) URL on this machine")
    else:
        raise HTTPException(400, f"unknown usage source '{kind}'")
    return {kind: arg}


_by_name: dict[str, tuple[float, list[int]]] = {}


def pids_named(name: str) -> list[int]:
    """The processes called `name`, looked up at most every 2 s."""
    at, pids = _by_name.get(name, (0.0, []))
    if time.monotonic() - at > 2 and psutil is not None:
        pids = [p.pid for p in psutil.process_iter(["name"]) if p.info["name"] == name]
        _by_name[name] = (time.monotonic(), pids)
    return pids


GROWING = 32 * 2**20  # less than this counts as level, not growth


@dataclass
class Reservation:
    name: str
    size: int  # bytes kept for the program; 0 for a dynamic one
    level: str  # low / high / max
    key: str | None  # the key that made it (None: the web UI)
    pid: int | None = None  # its program: the reservation ends when it exits
    started: float | None = None  # the pid's create time, so a reused pid isn't taken for it
    usage_from: dict[str, Any] | None = None  # how its VRAM is measured (clean_usage); None: pid and its children
    # Dynamic: no size; it's what the program uses plus headroom, and at least `initial` (in all) until the program's
    # VRAM has grown and then held level for settle_s, or for initial_s at most.
    dynamic: bool = False
    initial: int = 0
    headroom: int = 0
    settle_s: float = 10.0
    initial_s: float = 120.0
    base: int = 0  # the program's VRAM when the reservation was made
    peak: int = 0
    last_growth: float = 0.0
    release: dict[str, Any] | None = None
    kill: dict[str, Any] | None = None
    grace_s: float = 15.0
    since: float = field(default_factory=time.time)
    state: str = "held"  # held / releasing / killing

    def __post_init__(self) -> None:
        self.gone = asyncio.Event()  # set when it ends, for whoever waits on a release
        self.reported = 0  # the last value from a usage url

    def pids(self) -> list[int]:
        """The processes whose VRAM counts as its program's."""
        kind, arg = next(iter(self.usage_from.items())) if self.usage_from else (None, None)
        roots = arg if kind == "pids" else pids_named(arg) if kind == "process" else [self.pid] if self.pid else []
        return [p for root in roots for p in process_tree(root)]

    def alive(self) -> bool:
        """Its program still runs: the pid, else any of its usage pids or named processes (always true otherwise)."""
        if psutil is None:
            return True
        if self.pid is not None:
            try:
                p = psutil.Process(self.pid)
                return p.is_running() and (self.started is None or abs(p.create_time() - self.started) < 1)
            except psutil.Error:
                return False
        kind, arg = next(iter(self.usage_from.items())) if self.usage_from else (None, None)
        if kind == "pids":
            return any(psutil.pid_exists(p) for p in arg)
        if kind == "process":
            return bool(pids_named(arg))
        return True

    def usage(self, per_pid: dict[int, int]) -> int:
        if self.usage_from and "url" in self.usage_from:
            return self.reported
        return sum(per_pid.get(p, 0) for p in self.pids())

    async def poll(self) -> None:
        """Ask a usage url for the program's VRAM."""
        if not (self.usage_from and "url" in self.usage_from):
            return
        try:
            async with httpx.AsyncClient(timeout=2) as c:
                d = (await c.get(self.usage_from["url"])).json()
            self.reported = int(d["vram"]) if "vram" in d else int(float(d["vram_gb"]) * 2**30)
        except Exception:
            pass  # keep the last value

    def observe(self, used: int, now: float) -> None:
        if used > self.peak + GROWING:
            self.peak, self.last_growth = used, now

    def starting(self, now: float) -> bool:
        """A dynamic reservation still holds its initial size: its program hasn't grown and settled yet."""
        if not self.dynamic or not self.initial or now - self.since > self.initial_s:
            return False
        grew = self.peak > self.base + GROWING
        return not (grew and now - self.last_growth >= self.settle_s)

    def room(self, per_pid: dict[int, int]) -> int:
        """What's kept free for it beyond what its program uses."""
        if self.state == "killing":
            return 0
        used = self.usage(per_pid)
        if not self.dynamic:  # what the program takes after the reservation comes out of its size
            return max(0, self.size - max(0, used - self.base))
        total = used + self.headroom
        if self.starting(time.time()):
            total = max(total, self.initial)
        return max(0, total - used)

    def frees(self, per_pid: dict[int, int]) -> int:
        """What taking it back would free: its room, and what its program uses unless it's only dropped."""
        if self.release == {"drop": True} and not self.kill:
            return self.room(per_pid)
        used = self.usage(per_pid)
        return self.room(per_pid) + (used if self.dynamic else min(self.size, max(0, used - self.base)))

    def public(self, per_pid: dict[int, int], priority: int) -> dict[str, Any]:
        used, room = self.usage(per_pid), self.room(per_pid)
        return {"name": self.name, "level": self.level, "priority": priority, "key": self.key, "pid": self.pid,
                "since": self.since, "state": self.state, "dynamic": self.dynamic,
                "size": used + room if self.dynamic else self.size, "room": room, "used": used,
                "initial": self.initial, "headroom": self.headroom, "starting": self.starting(time.time()),
                "usage": next(iter(self.usage_from), None) if self.usage_from else ("pid" if self.pid else None),
                "grace_s": self.grace_s,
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
            self.drop(r.name, f"its program ({f'pid {r.pid}' if r.pid else 'every process it measured'}) exited")

    async def poll(self, per_pid: dict[int, int]) -> None:
        """Every few seconds (core.monitor): read usage urls and follow each program's growth."""
        await asyncio.gather(*(r.poll() for r in self.items.values()))
        now = time.time()
        for r in self.items.values():
            r.observe(r.usage(per_pid), now)

    def owner(self, pid: int) -> str | None:
        """The reservation whose program `pid` is, if any."""
        return next((r.name for r in self.items.values() if pid in r.pids()), None)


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
