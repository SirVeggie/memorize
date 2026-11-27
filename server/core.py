"""Memorize core: the configuration, model workers, memory admission and stats.

Every model is a worker process (a llama-server, or a Python server in its own venv) that Memorize starts on demand on a
free local port and stops when idle. Models are grouped (stt, tts, llm, embed, post) and spread over slots: models in
one slot swap, models in different slots stay loaded side by side. Before anything loads, the scheduler (scheduler.py)
checks that it fits in the memory budget and picks what to evict, or refuses.
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
import copy
import dataclasses
import hashlib
import json
import os
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx
import yaml
from fastapi import HTTPException

SERVER = Path(__file__).resolve().parent
ROOT = SERVER.parent
STATE = ROOT / "state"


def log(msg: str) -> None:
    print(f"[memorize] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"'))


load_env_file(ROOT / ".env")
CONFIG_PATH = Path(os.environ.get("MEMORIZE_CONFIG", ROOT / "config.yaml"))

import auth  # noqa: E402
import scheduler  # noqa: E402
from cmdline import BUILTIN, apply_macros, for_platform, macro_value, split_cmd  # noqa: E402
import machine  # noqa: E402
from machine import GPU, process_tree, psutil, ram_of  # noqa: E402
from scheduler import Scheduler, Unit  # noqa: E402
import reserve  # noqa: E402

client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10))  # to the workers


# --------------------------------------------------------------------------- #
# Workers and swapping
# --------------------------------------------------------------------------- #
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def expand(value: str, port: int) -> str:
    return str(value).replace("${PORT}", str(port))


@dataclass
class ModelConfig:
    name: str
    category: str
    cmd: list[str]
    cwd: Path
    env: dict[str, str]
    health: str = "/health"
    aliases: list[str] = field(default_factory=list)
    start_timeout: float = 300.0
    ttl: float = 0.0  # seconds idle before unloading; 0 = keep loaded
    description: str = ""
    # TTS only: how text is handed to the model. See speech.CHUNKERS.
    #   sentence  Memorize splits text into sentences and streams each one as it is done
    #   native    the model streams by itself; it gets the whole text in one piece
    streaming: str = "sentence"
    # TTS only: the voice list, served without loading the model.
    #   voices      fixed voice names
    #   voices_dir  folder whose *.wav file names are added as voices (read on every request)
    # With neither set, the worker is asked, which loads the model.
    voices: list[str] | None = None
    voices_dir: Path | None = None
    default_voice: str | None = None
    # TTS only: tags like [whispering] that set a style. Once used, a style tag is repeated on the
    # following chunks until another style tag or [normal]. See speech.carry_styles.
    style_tags: list[str] = field(default_factory=list)
    sound_tags: list[str] = field(default_factory=list)  # one-off tags like [laugh]; listed only
    # For clients: free-form capability flags (e.g. speed, cloning) and a Markdown guide file,
    # read on every request so it can be edited without a restart.
    features: dict[str, Any] = field(default_factory=dict)
    guide: Path | None = None
    # What a client may set besides text and voice: a JSON Schema object with UI hints (settings.py). Published in
    # the model info and checked on every request; None = options pass unchecked.
    settings: dict[str, Any] | None = None
    # Variants: `base` names another model whose worker this one shares (no reload when switching
    # between them); everything not set on the variant comes from the base. `post` names a post
    # processor from the config's `post:` section that the audio is run through (e.g. lavasr).
    base: str | None = None
    post: str | None = None
    # TTS: cut the text at style tags and [normal] mid-chunk, for workers that apply a style per generation
    # (Zonos, VoxCPM2).
    split_at_styles: bool = False
    # TTS: any bracketed text is a style tag (not only style_tags), e.g. [warm, teasing, a little smug] for VoxCPM2.
    free_form_styles: bool = False
    # The model to use instead when this one doesn't fit in memory (e.g. its CPU variant). See scheduler.py.
    fallback: str | None = None
    # A faster model in another slot (e.g. the GPU variant of this CPU model) that loads next to this one under high
    # demand and takes part of the load: once `burst_at` requests are in flight here, or a request carries a batch of
    # `burst_batch` inputs or more (embeddings). It loads as the scheduler allows, and unloads by its own ttl.
    burst: str | None = None
    burst_at: int = 2
    burst_batch: int | None = None
    # CPU priority (normal, low, idle): low for batch work on the CPU, so it doesn't slow live speech or the desktop
    cpu_priority: str = "normal"
    ram_max: int = 0  # bytes; Linux with systemd: past this the worker is stopped, instead of the system swapping


STREAMING_MODES = ("sentence", "native")


def launch_spec(cfg: ModelConfig) -> list[Any]:
    """The settings a worker process is started with: a loaded worker whose spec differs from its model's config runs
    on an older config until it is loaded again."""
    return [cfg.cmd, str(cfg.cwd), cfg.env, cfg.health, cfg.cpu_priority, cfg.ram_max]


def fingerprint(cfg: ModelConfig) -> str:
    """What a worker was started from: its config, and the size and time of the files its command names (for a Python
    script, every .py file beside it). A worker left from the last run is adopted only if this still matches, so a
    changed config or worker code loads afresh."""
    h = hashlib.sha256(json.dumps(launch_spec(cfg)).encode())
    for part in cfg.cmd:
        f = Path(part) if Path(part).is_absolute() else cfg.cwd / part
        with contextlib.suppress(OSError):
            if f.is_file():
                for g in sorted(f.parent.glob("*.py")) if f.suffix == ".py" else [f]:
                    st = g.stat()
                    h.update(f"{g}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


class Worker:
    def __init__(self, cfg: ModelConfig, port: int | None = None) -> None:
        self.cfg = cfg
        self.name = cfg.name
        self.port = port or free_port()
        self.proc: subprocess.Popen | machine.Service | None = None
        self.tail: asyncio.Task | None = None  # copies a service's log into ours (machine.tail)
        self.inflight = 0
        self.idle = asyncio.Event()
        self.idle.set()
        self.last_used = time.monotonic()
        self.started_at = 0.0
        self.load_s = 0.0
        self.ttl = SCHED.timers.get(cfg.name, cfg.ttl)  # idle seconds before unloading; the web UI can change it
        self.grace_until = 0.0  # monotonic: stays loaded until then, after a timer was cut below its idle time
        self.error: str | None = None  # last request failure; the next request restarts the worker
        self.over = False  # loaded past the ceiling (scheduler.Unit.over)

    def set_ttl(self, ttl: float) -> None:
        """A new idle timer that keeps the idle time so far. One already run out gives the model 5 minutes, in case
        the change was a misclick."""
        self.ttl = max(0.0, ttl)
        now = time.monotonic()
        if self.ttl > 0 and now - self.last_used >= self.ttl:
            self.grace_until = now + 300
        else:
            self.grace_until = 0.0

    def unload_in(self) -> float | None:
        """Seconds until the idle timer unloads it, None when it never does."""
        if self.ttl <= 0:
            return None
        now = time.monotonic()
        return max(0.0, self.ttl - (now - self.last_used), self.grace_until - now)

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    async def start(self) -> None:
        cfg = self.cfg
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PORT": str(self.port)}
        env.update({k: expand(v, self.port) for k, v in cfg.env.items()})
        cmd = [expand(part, self.port) for part in cfg.cmd]
        exe = Path(cmd[0])
        if not exe.is_absolute() and (cfg.cwd / exe).exists():
            # abspath, not resolve(): a Linux venv's python is a symlink to the base interpreter, and following it
            # loses the venv
            cmd[0] = os.path.abspath(cfg.cwd / exe)
        log(f"starting {cfg.category}:{self.name} on port {self.port}")
        started = time.monotonic()
        try:
            if keep_workers():
                files = self.files
                with contextlib.suppress(OSError):
                    os.remove(files + ".log")
                self.proc = await asyncio.to_thread(
                    machine.spawn_service, cmd, cfg.cwd, env, f"{self.name}-{self.port}", files, str(HEARTBEAT),
                    KEEP_GRACE, cfg.cpu_priority, cfg.ram_max)
                self.tail = asyncio.create_task(machine.tail(files + ".log"))
            else:
                self.proc = machine.spawn(cmd, cfg.cwd, env, priority=cfg.cpu_priority, ram_max=cfg.ram_max,
                                          unit=f"{self.name}-{self.port}")
            deadline = started + cfg.start_timeout
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"{self.name} exited with code {self.proc.returncode} while starting")
                with contextlib.suppress(httpx.HTTPError):
                    r = await client.get(self.base + cfg.health, timeout=2)
                    if r.status_code == 200:
                        self.started_at = time.monotonic()
                        self.load_s = self.started_at - started
                        log(f"{self.name} ready in {self.load_s:.1f}s")
                        return
                await asyncio.sleep(0.25)
            raise RuntimeError(f"{self.name} did not become healthy within {cfg.start_timeout:.0f}s")
        except BaseException as e:  # also a cancelled request: a half-started worker must not outlive it
            if isinstance(e, asyncio.CancelledError):
                log(f"{self.name}: load cancelled")
            await asyncio.shield(self.stop("load cancelled" if isinstance(e, asyncio.CancelledError) else "load failed"))
            raise

    async def stop(self, why: str = "") -> None:
        """Stop the worker; `why` goes in the log, so an unload mid-request can be traced to its cause."""
        if self.proc is None:
            return
        proc, self.proc = self.proc, None
        SCHED.unloaded(self.name)
        if proc.poll() is None:
            busy = f", {self.inflight} request(s) in flight" if self.inflight else ""
            log(f"stopping {self.cfg.category}:{self.name}" + (f" ({why}{busy})" if why or busy else ""))
            machine.stop(proc)
            try:
                await asyncio.to_thread(proc.wait, 10)
            except subprocess.TimeoutExpired:
                machine.stop(proc, force=True)
                await asyncio.to_thread(proc.wait)
        await self.forget(isinstance(proc, machine.Service))

    @property
    def unit(self) -> str:
        return machine.unit_name(f"{self.name}-{self.port}")

    @property
    def files(self) -> str:
        """Where a service worker's log and spec go: <files>.log and <files>.json."""
        return str(WORKER_FILES / self.unit.removesuffix(".service"))

    async def forget(self, service: bool) -> None:
        """After it stopped: its last output, then its files and its place in workers.json."""
        if self.tail is not None:
            await asyncio.sleep(0.3)
            self.tail.cancel()
            self.tail = None
        if service:
            for ext in (".log", ".json"):
                with contextlib.suppress(OSError):
                    os.remove(self.files + ext)
        if KEPT.pop(self.unit, None) is not None:
            save_kept()


class Category:
    """One slot: its models swap, at most one is loaded."""

    def __init__(self, name: str, models: dict[str, ModelConfig], default: str | None, swap_wait: float) -> None:
        self.name = name
        self.models = models
        self.default = default or next(iter(models), None)
        self.swap_wait = swap_wait
        self.current: Worker | None = None
        self.loading: str | None = None  # the model being started, for the web UI
        self.load_error: dict[str, str] = {}  # model -> why its last load failed
        self.lock = asyncio.Lock()
        self.lookup: dict[str, str] = {}
        for cfg in models.values():
            self.lookup[cfg.name.lower()] = cfg.name
            for alias in cfg.aliases:
                self.lookup[str(alias).lower()] = cfg.name

    def resolve(self, requested: str | None) -> str:
        if requested and requested.lower() in self.lookup:
            return self.lookup[requested.lower()]
        if self.current is not None:
            return self.current.name
        if self.default is None:
            raise HTTPException(503, f"no {self.name} models configured")
        return self.default

    def worker_name(self, name: str) -> str:
        """The model whose process serves `name`: its base for a variant, else itself."""
        return self.models[name].base or name

    def is_loaded(self, name: str) -> bool:
        return self.current is not None and self.current.name == self.worker_name(name)

    async def _ensure(self, name: str) -> Worker:
        async with self.lock:
            cur = self.current
            if cur is not None and cur.name == name and cur.alive() and not cur.error:
                return cur
            if cur is not None:
                why = "restart after a failed request" if cur.error else f"swap to {name}" if cur.name != name else "not running"
                if cur.error:
                    log(f"restarting {cur.name} after a failed request: {cur.error}")
                elif cur.inflight and cur.alive():
                    log(f"waiting for {cur.inflight} request(s) on {cur.name} before swapping to {name}")
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(cur.idle.wait(), self.swap_wait)
                await cur.stop(why)
                self.current = None
            worker = Worker(self.models[name])
            self.loading = name
            try:
                with gpu_work(name):
                    await worker.start()
            except Exception as e:
                await worker.stop("load failed")
                self.load_error[name] = str(e)
                raise HTTPException(503, f"could not load {name}: {e}") from e
            finally:
                self.loading = None
            self.load_error.pop(name, None)
            if isinstance(worker.proc, machine.Service):
                keep(self, worker)
            SCHED.loaded(name, worker.load_s)
            stats(name)["loads"] += 1
            stats(name)["load_s"] = round(worker.load_s, 1)
            self.current = worker
            return worker

    @contextlib.asynccontextmanager
    async def use(self, requested: str | None):
        """Hold the worker for `requested` (a model, alias or variant). Variants share their base's worker."""
        name = self.worker_name(self.resolve(requested))
        while True:
            worker = await self._ensure(name)
            # A swap may have happened between _ensure and here; retry if so.
            if self.current is worker:
                break
        worker.inflight += 1
        worker.idle.clear()
        speech = self.name.split(":")[0] in ("stt", "tts")
        if speech:
            note_activity()
        requested = self.resolve(requested)
        SCHED.touch(requested)
        SCHED.touch(name)
        try:
            with gpu_work(name):
                yield worker
        finally:
            worker.inflight -= 1
            worker.last_used = time.monotonic()
            SCHED.touch(requested)
            SCHED.touch(name)
            if worker.inflight == 0:
                worker.idle.set()
            if speech:
                note_activity()

    async def unload(self, why: str = "") -> None:
        async with self.lock:
            if self.current is not None:
                await self.current.stop(why)
                self.current = None


class Group:
    """All models of one kind (stt, tts, llm, embed), spread over slots (a model's `slot` setting). Models in one slot
    swap; each slot keeps its own model loaded, so different slots stay up side by side. Has the same interface as
    Category; a request without a known model goes to the default model's slot."""

    def __init__(self, name: str, slots: dict[str, Category], default: str | None) -> None:
        self.name = name
        self.slots = slots
        self.models = {n: m for c in slots.values() for n, m in c.models.items()}
        self.lookup = {k: v for c in slots.values() for k, v in c.lookup.items()}
        self.slot_of = {n: c for c in slots.values() for n in c.models}
        self.default = default if default in self.models else next(iter(self.models), None)

    @property
    def main(self) -> Category | None:
        return self.slot_of.get(self.default) if self.default else None

    @property
    def current(self) -> Worker | None:
        """The loaded worker of the default model's slot; for speech, the loaded model used last."""
        if self.name in SPEECH:
            up = [c.current for c in self.slots.values() if c.current is not None and c.current.alive()]
            if up:
                return max(up, key=lambda w: SCHED.last_used.get(w.name, 0))
        return self.main.current if self.main else None

    def resolve(self, requested: str | None) -> str:
        if requested and requested.lower() in self.lookup:
            return self.lookup[requested.lower()]
        if self.name in SPEECH and (w := self.current) is not None:  # the speech model used last, while it's loaded
            return w.name
        if self.main is None:
            raise HTTPException(503, f"no {self.name} models configured")
        return self.main.resolve(None)

    def worker_name(self, name: str) -> str:
        return self.slot_of[name].worker_name(name)

    def is_loaded(self, name: str) -> bool:
        return self.slot_of[name].is_loaded(name)

    def loaded(self) -> list[str]:
        return [c.current.name for c in self.slots.values() if c.current is not None]

    def _running(self, name: str) -> Worker | None:
        w = self.slot_of[name].current
        return w if w is not None and w.name == self.worker_name(name) and w.alive() and not w.error else None

    async def _spread(self, name: str, size: int) -> str:
        """`name`, or its burst model under high demand (a batch of burst_batch inputs or more, or burst_at requests in
        flight on `name`). Starts loading the burst model when it isn't up: a big batch waits for that load (the burst
        model loads faster than a CPU gets through the batch), other requests go to `name` meanwhile."""
        cfg = self.models[name]
        if not cfg.burst:
            return name
        primary = self._running(name)
        waiting = primary.inflight if primary else 0
        big = cfg.burst_batch is not None and size >= cfg.burst_batch
        if not big and waiting < cfg.burst_at:
            return name
        helper = self._running(cfg.burst)
        if helper is not None:  # a big batch goes to the faster model unless it's busier; spill-over to the less busy
            return cfg.burst if helper.inflight < waiting or (big and helper.inflight == waiting) else name
        task = _bursting.get(cfg.burst)
        if task is None and time.monotonic() >= BURST_RETRY.get(cfg.burst, 0):
            why = f"a batch of {size}" if big else f"{waiting} requests in flight"
            task = _bursting[cfg.burst] = asyncio.create_task(self._load_burst(name, cfg.burst, why))
        if big and task is not None:
            await asyncio.shield(task)  # a client giving up doesn't cancel the load
            if self._running(cfg.burst) is not None:
                return cfg.burst
        return name

    async def _load_burst(self, name: str, burst: str, why: str) -> None:
        try:
            log(f"high demand on {name} ({why}): loading {burst} next to it")
            SCHED.log("burst", burst, f"next to {name}: {why}")
            await admit_model(self, burst, fallbacks=False)
        except HTTPException:  # no room at its priority (admit logged why); try again on later demand
            BURST_RETRY[burst] = time.monotonic() + 60
        except Exception as e:
            BURST_RETRY[burst] = time.monotonic() + 60
            log(f"loading {burst} failed: {e!r}")
        finally:
            _bursting.pop(burst, None)

    @contextlib.asynccontextmanager
    async def use(self, requested: str | None, size: int = 0):
        """Like Category.use, but a model that isn't loaded is admitted by the scheduler first: it may evict other
        models, run on its fallback instead, or be refused (503). `size`: the request's batch size, for burst."""
        name = self.resolve(requested)
        SCHED.requested(name)  # what the client wanted, even when it runs on the fallback
        name = await self._spread(name, size)
        slot = self.slot_of[name]
        fb = self.models[name].fallback
        if (not slot.is_loaded(name) and fb in self.models and self.slot_of[fb].is_loaded(fb)
                and time.monotonic() < FALLBACK_RETRY.get(name, 0)):
            name, slot = fb, self.slot_of[fb]  # on the fallback; the preferred model is retried now and then
        elif not slot.is_loaded(name) or (slot.current is not None and (slot.current.error or not slot.current.alive())):
            name = await admit_model(self, name)
            slot = self.slot_of[name]
        start_warm(name)
        async with slot.use(name) as w:
            yield w

    async def unload(self, why: str = "") -> None:
        for c in self.slots.values():
            await c.unload(why)


GROUPS = ("stt", "tts", "llm", "decision", "embed")
SECTIONS = (*GROUPS, "post")
OWN_SLOTS = ("llm", "decision", "stt", "tts")  # a slot per model: the scheduler decides which fit side by side
SPEECH = ("stt", "tts")  # groups whose older loaded models give way first (scheduler.rank)


def read_config(path: Path) -> dict[str, Any]:
    """config.yaml plus the files it includes (e.g. llm.yaml): their model sections, macros, sets and footprints
    are merged into it. An included file that doesn't exist is skipped (local.yaml is per machine)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for inc in raw.get("include") or []:
        if not (path.parent / inc).is_file():
            continue
        extra = yaml.safe_load((path.parent / inc).read_text(encoding="utf-8")) or {}
        for key, value in extra.items():
            if key in SECTIONS and isinstance(value, dict):
                section = raw.setdefault(key, {}) or {}
                raw[key] = section
                for sub, v in value.items():
                    if sub in ("models", "defaults") and isinstance(v, dict):
                        section[sub] = {**(section.get(sub) or {}), **v}
                    else:
                        section.setdefault(sub, v)
            elif isinstance(value, dict) and isinstance(raw.get(key) or {}, dict):  # macros, sets, converse, ...
                raw[key] = {**(raw.get(key) or {}), **value}
            else:
                raw.setdefault(key, value)
    return raw


def load_config(path: Path) -> tuple[dict[str, Group], dict[str, Category], dict[str, Any]]:
    """Returns the groups, the post processors (one single-model category each) and the raw config."""
    raw = read_config(path)
    base = path.parent
    swap_wait = float(raw.get("swapWait", 30))
    post_names = set((raw.get("post") or {}).keys())
    global_macros = {**BUILTIN, **{str(k): macro_value(str(k), v) for k, v in (raw.get("macros") or {}).items()}}
    ram_max_default = (raw.get("budget") or {}).get("worker_ram_max_gb", 0)  # GB; a model's ramMax overrides it

    def build(cat: str, name: str, m: dict) -> ModelConfig:
        macros = {**global_macros, **{str(k): macro_value(str(k), v) for k, v in (m.get("macros") or {}).items()}}
        cmd = m["cmd"]
        cmd = split_cmd(apply_macros(cmd, macros)) if isinstance(cmd, str) else [apply_macros(str(c), macros) for c in cmd]
        streaming = str(m.get("streaming", "sentence")).lower()
        if cat == "tts" and streaming not in STREAMING_MODES:
            raise ValueError(f"{name}: streaming must be one of {', '.join(STREAMING_MODES)}")
        if m.get("post") and m["post"] not in post_names:
            raise ValueError(f"{name}: post processor '{m['post']}' is not in the post: section")
        priority = str(m.get("cpuPriority", "normal"))
        if priority not in machine.PRIORITIES:
            raise ValueError(f"{name}: cpuPriority must be one of {', '.join(machine.PRIORITIES)}")
        ram_max = for_platform(m.get("ramMax", ram_max_default))
        return ModelConfig(
                name=name,
                category=cat,
                cmd=cmd,
                cwd=(base / apply_macros(str(m.get("cwd", ".")), macros)).resolve(),
                env={str(k): apply_macros(str(v), macros) for k, v in (m.get("env") or {}).items()},
                health=m.get("health", "/health"),
                aliases=list(m.get("aliases") or []),
                start_timeout=float(m.get("startTimeout", raw.get("startTimeout", 300))),
                ttl=float(m.get("ttl", raw.get("ttl", 0))),
                description=m.get("description", ""),
                streaming=streaming,
                voices=[str(v) for v in m["voices"]] if "voices" in m else None,
                voices_dir=(base / m["voicesDir"]).resolve() if m.get("voicesDir") else None,
                default_voice=m.get("defaultVoice"),
                style_tags=[str(t).strip("[] ").lower() for t in (m.get("styleTags") or [])],
                sound_tags=[str(t).strip("[] ") for t in (m.get("soundTags") or [])],
                features=dict(m.get("features") or {}),
                guide=(base / m["guide"]).resolve() if m.get("guide") else None,
                settings=m.get("settings") or None,
                base=m.get("base"),
                post=m.get("post"),
                split_at_styles=bool(m.get("splitAtStyles", False)),
                free_form_styles=bool(m.get("freeFormStyles", False)),
                fallback=m.get("fallback"),
                burst=m.get("burst"),
                burst_at=max(1, int(m.get("burstAt", 2))),
                burst_batch=int(m["burstBatch"]) if m.get("burstBatch") else None,
                cpu_priority=priority,
                ram_max=int(float(ram_max or 0) * scheduler.GB),
            )

    groups: dict[str, Group] = {}
    for cat in GROUPS:
        section = raw.get(cat) or {}
        defaults = section.get("defaults") or {}
        raw_models = {n: {**defaults, **(m or {})} for n, m in (section.get("models") or {}).items()}
        by_slot: dict[str, dict[str, ModelConfig]] = {}
        for name, m in raw_models.items():
            if m.get("base"):
                parent = raw_models.get(m["base"])
                if parent is None or parent.get("base"):
                    raise ValueError(f"{name}: base '{m['base']}' must be a non-variant model in {cat}")
                # Inherit everything from the base except its names (so also its slot: they share a worker).
                m = {**{k: v for k, v in parent.items() if k != "aliases"}, **m}
                m.setdefault("slot", parent.get("slot") or (m["base"] if cat in OWN_SLOTS else cat))
            # Models each get their own slot unless they name one: the scheduler decides which fit side by side.
            slot = str(m.get("slot") or (name if cat in OWN_SLOTS else cat))
            by_slot.setdefault(slot, {})[name] = build(cat, name, m)
        default = section.get("default")
        slots = {slot: Category(cat if slot == cat else f"{cat}:{slot}", models,
                                default if default in models else None, swap_wait)
                 for slot, models in by_slot.items()}
        groups[cat] = Group(cat, slots, default)
        for name, m in groups[cat].models.items():
            if m.burst and (m.burst not in groups[cat].models or groups[cat].slot_of[m.burst] is groups[cat].slot_of[name]):
                raise ValueError(f"{name}: burst '{m.burst}' must be a {cat} model in another slot")

    post: dict[str, Category] = {}
    for name, m in (raw.get("post") or {}).items():
        post[name] = Category(f"post:{name}", {name: build("post", name, m)}, name, swap_wait)
    return groups, post, raw


CATEGORIES, POST, RAW_CONFIG = load_config(CONFIG_PATH)
STT = CATEGORIES["stt"]
TTS = CATEGORIES["tts"]
LLM = CATEGORIES["llm"]
DECISION = CATEGORIES["decision"]
EMBED = CATEGORIES["embed"]
ALL_CATEGORIES = [*(c for g in CATEGORIES.values() for c in g.slots.values()), *POST.values()]


def category_of(name: str) -> Category | None:
    """The slot (or post processor) that serves model `name`."""
    return next((c for c in ALL_CATEGORIES if name in c.models), None)


def group_of(name: str) -> str | None:
    """stt, tts, llm, decision, embed or post."""
    for g, group in CATEGORIES.items():
        if name in group.models:
            return g
    return "post" if name in POST else None


# --------------------------------------------------------------------------- #
# Memory scheduling (scheduler.py decides; this part measures, loads and evicts)
# --------------------------------------------------------------------------- #
SCHED = Scheduler(RAW_CONFIG, STATE)
RESERVE = reserve.Reservations(STATE / "reservations.json", lambda m: log(m))
LOAD_LOCK = asyncio.Lock()  # one load at a time: parallel loads were slow here, and it keeps measurements clean
FALLBACK_RETRY: dict[str, float] = {}  # model -> when to try it again after running on its fallback
BURST_RETRY: dict[str, float] = {}  # burst model -> when to try loading it again after it didn't fit
_bursting: dict[str, asyncio.Task] = {}  # burst model -> its load under way
MODEL_FILE_FLAGS = ("-m", "--model", "--mmproj", "-md", "--model-draft")


def estimate(name: str) -> tuple[int, int] | None:
    """A first guess at a llama-server model's footprint before it was ever measured: its GGUF files (weights,
    projector, draft model) plus the KV cache for its context."""
    cat = category_of(name)
    if cat is None or name not in cat.models:
        return None
    cfg = cat.models[name]
    args = cfg.cmd
    vram = 0
    for i, flag in enumerate(args[:-1]):
        if flag in MODEL_FILE_FLAGS:
            if flag == "--mmproj" and "--no-mmproj-offload" in args:
                continue
            f = Path(args[i + 1])
            f = f if f.is_absolute() else cfg.cwd / f
            with contextlib.suppress(OSError):
                vram += f.stat().st_size
    if not vram:
        return None
    ctx = next((int(args[i + 1]) for i, a in enumerate(args[:-1]) if a in ("-c", "--ctx-size") and args[i + 1].isdigit()), 8192)
    return vram + int((0.6 + ctx / 32000 * 0.9) * scheduler.GB), int(1.5 * scheduler.GB)


SCHED.estimate = estimate
SCHED.speech_role = lambda name: ((g, CATEGORIES[g].worker_name(name)) if (g := group_of(name)) in SPEECH else None)


def model_files(name: str) -> list[Path]:
    """The model files on a llama-server command line (weights, projector, draft model)."""
    cat = category_of(name)
    if cat is None or name not in cat.models:
        return []
    cfg = cat.models[cat.worker_name(name)]
    files = [Path(cfg.cmd[i + 1]) for i, flag in enumerate(cfg.cmd[:-1]) if flag in MODEL_FILE_FLAGS]
    return [f if f.is_absolute() else cfg.cwd / f for f in files]


_prefetching: dict[Path, int] = {}  # file -> size, being read ahead


def prefetch(name: str) -> None:
    """Read a model's files ahead of its load, in the background, so they're in the OS file cache when the load gets
    its turn (loads go one at a time; the models are on a SATA SSD here, ~0.5 GB/s, and a file read once stays cached
    until the RAM is needed). Skipped when the RAM to hold them isn't free beyond the reserve."""
    for f in model_files(name):
        try:
            size = f.stat().st_size
        except OSError:
            continue
        if f in _prefetching or size > free_ram() - sum(_prefetching.values()):
            continue
        _prefetching[f] = size
        asyncio.create_task(_read_through(f, size))


async def _read_through(f: Path, size: int) -> None:
    def read() -> None:
        buf = bytearray(16 * 2**20)
        with open(f, "rb", buffering=0) as fh:
            while fh.readinto(buf):
                pass
    try:
        t0 = time.monotonic()
        await asyncio.to_thread(read)
        if time.monotonic() - t0 > 2:  # a quick one was cached already
            log(f"read {f.name} ahead ({size / scheduler.GB:.1f} GB) in {time.monotonic() - t0:.0f}s")
    except OSError as e:
        log(f"reading {f.name} ahead failed: {e}")
    finally:
        _prefetching.pop(f, None)


async def measure_units(fresh: bool = True, reservations: bool = False) -> tuple[list[Unit], dict[str, Any]]:
    """The loaded models as the scheduler sees them, and the GPU reading. Also updates the room VRAM reservations
    keep; with reservations, they come along as units that a higher-priority load may take back."""
    gpu = await GPU.read(fresh=fresh)
    per = gpu.get("per_pid") or {}
    SCHED.reserved = RESERVE.room(per)
    units = []
    for cat in ALL_CATEGORIES:
        w = cat.current
        if w is None or not w.alive():
            continue
        pids = process_tree(w.proc.pid)
        units.append(Unit(w.name, cat.name, sum(per.get(p, 0) for p in pids), ram_of(pids) or 0, w.inflight, cat.unload,
                          over=w.over))
    if reservations:
        units += [reservation_unit(r, per) for r in RESERVE.items.values() if r.state == "held"]
    return units, gpu


def reservation_unit(r: reserve.Reservation, per: dict[int, int]) -> Unit:
    return Unit(f"reservation {r.name}", f"reservation:{r.name}", r.frees(per), 0, 0,
                lambda why, r=r: reclaim(r, why), external=SCHED.reserve_priority[r.level])


def free_ram() -> int:
    return psutil.virtual_memory().available - SCHED.ram_reserve if psutil is not None else 1 << 50


def model_loaded(model: str) -> bool:
    for group in CATEGORIES.values():
        if model in group.models:
            return group.is_loaded(model)
    return model in POST and POST[model].is_loaded(model)


async def evict(units: list[Unit], why: str) -> None:
    if not units:
        return
    before = (await GPU.read(fresh=True)).get("used") or 0
    for u in units:
        SCHED.log("evicted", u.name, why)
        log(f"evicting {u.name} ({u.vram / scheduler.GB:.1f} GB): {why}")
        await u.evict(why)
    expect = before - int(sum(u.vram for u in units if u.external is None) * 0.8)  # a reservation may free only room
    for _ in range(20):  # freed memory shows up a moment after the processes exit
        if ((await GPU.read(fresh=True)).get("used") or 0) <= expect:
            break
        await asyncio.sleep(0.5)


Option = tuple[str, str, str, Callable[[], Awaitable[Any]]]  # (requested model, scheduled name, slot, load)


def mark_over(name: str) -> None:
    for c in ALL_CATEGORIES:
        if c.current is not None and c.current.name == name:
            c.current.over = True


async def admit(options: list[Option], only_idle: bool = False, force: bool = False) -> str:
    """Make room for the first option that can load (the requested model, then its fallbacks) and load it, one load at a
    time. Returns the requested-model name that was loaded. Raises 503 when nothing fits (after waiting, if its set
    says so). force: load without evicting anything, past the ceiling; if the card runs out, the load just fails.
    A model whose set tries first (try_first) does that before evicting, when its footprint fits on the card."""
    first = options[0][1]
    policy = SCHED.policy(first)
    on_full = policy.on_full if policy else "fallback"
    tries = options if on_full in ("fallback", "wait") else options[:1]
    deadline = time.monotonic() + (policy.wait_s if policy is not None and on_full == "wait" else 0)
    while True:
        async with LOAD_LOCK:
            units, gpu = await measure_units(reservations=True)
            used_v, free_r = gpu.get("used") or 0, free_ram()
            reasons = []
            for requested, name, slot, load in tries:
                if model_loaded(name) and not any(c.current is not None and c.current.name == name and c.current.error
                                                  for c in ALL_CATEGORIES):
                    return requested  # e.g. the fallback is already up
                plan = SCHED.plan(name, slot, units, used_v, free_r, only_idle=only_idle)
                t0 = time.monotonic()
                if force or (plan.ok and plan.evict and not only_idle and SCHED.tries_first(name)):
                    trial = SCHED.try_plan(name, slot, units, used_v, free_r, None if force else gpu.get("total"))
                    if not trial.ok:
                        if force:
                            reasons.append(trial.reason)
                            continue
                    else:
                        what = "forced" if force else "tried"
                        try:
                            await load()
                        except HTTPException as e:
                            SCHED.log(f"{what} load failed", name, str(e.detail))
                            if force:
                                raise
                            log(f"loading {name} without evicting failed, evicting as planned: {e.detail}")
                        else:
                            mark_over(name)
                            for u in (await measure_units())[0]:
                                if u.name == name:
                                    SCHED.observe(name, u.vram, u.ram)
                            SCHED.log("loaded", name, f"{trial.need_vram / scheduler.GB:.1f} GB, {what} past the "
                                      f"ceiling without evicting, in {time.monotonic() - t0:.0f} s")
                            return requested
                if not plan.ok:
                    reasons.append(plan.reason)
                    continue
                await evict(plan.evict, f"making room for {name}")
                t0 = time.monotonic()
                await load()
                for u in (await measure_units())[0]:  # weights and KV cache are allocated by now
                    if u.name == name:
                        SCHED.observe(name, u.vram, u.ram)
                note = f"{plan.need_vram / scheduler.GB:.1f} GB" + (f", instead of {first} (doesn't fit)" if name != first else "")
                SCHED.log("loaded", name, f"{note}, in {time.monotonic() - t0:.0f} s")
                return requested
        if time.monotonic() < deadline:
            await asyncio.sleep(3)
            continue
        reason = reasons[0] if reasons else f"{first} can't load"
        SCHED.log("refused", first, reason)
        log(f"refused {first}: {reason}")
        raise HTTPException(503, reason, headers={"Retry-After": "30"})


async def admit_model(container: Group | Category, model: str, fallbacks: bool = True, only_idle: bool = False,
                      force: bool = False) -> str:
    """Admit a model (a variant loads its base's worker), trying its fallback chain if it doesn't fit."""
    if LOAD_LOCK.locked():  # it waits for another load: read its files meanwhile
        prefetch(model)
    options: list[Option] = []
    seen = set()
    m: str | None = model
    while m and m not in seen and m in container.models:
        seen.add(m)
        slot = container.slot_of[m] if isinstance(container, Group) else container
        wn = slot.worker_name(m)
        options.append((m, wn, slot.name, (lambda s=slot, w=wn: s._ensure(w))))
        m = container.models[m].fallback if fallbacks else None
    chosen = await admit(options, only_idle=only_idle, force=force)
    if chosen != model:
        FALLBACK_RETRY[model] = time.monotonic() + 60
    return chosen


_warming: set[str] = set()


def start_warm(trigger: str) -> None:
    """A request for a set's warm trigger (e.g. speech input for realtime-voice) loads the set's other members in the
    background, but only into room that's free or held by idle models."""
    for s, members in SCHED.warm_targets(trigger):
        if s.name not in _warming:
            _warming.add(s.name)
            asyncio.create_task(warm_set(s.name, members))


async def warm_set(set_name: str, members: list[list[str]], only_idle: bool = True) -> None:
    try:
        known = {n for g in CATEGORIES.values() for n in g.models}
        for alts in members:  # the members load one after another; their files can be read all at once, now
            if not any(model_loaded(a) for a in alts if "*" not in a):
                prefetch(next((a for a in alts if "*" not in a and a in known), ""))
        for alts in members:
            if any(model_loaded(a) for a in alts if "*" not in a):
                continue
            target = next((a for a in alts if "*" not in a and any(a in g.models for g in CATEGORIES.values())), None)
            if target is None:
                continue
            try:
                group = next(g for g in CATEGORIES.values() if target in g.models)
                await admit_model(group, target, fallbacks=False, only_idle=only_idle)
            except HTTPException as e:
                SCHED.log("warm skipped", target, f"for {set_name}: {e.detail}")
    except Exception as e:
        log(f"warming {set_name} failed: {e!r}")
    finally:
        _warming.discard(set_name)


async def monitor() -> None:
    """Measure every loaded model every few seconds (its peak becomes its learned footprint), save stats now and then,
    and when something outside Memorize (a game, say) pushes use past the ceiling, unload idle models."""
    ticks = 0
    while True:
        await asyncio.sleep(3)
        ticks += 1
        try:
            RESERVE.reap()
            await RESERVE.poll((await GPU.read(fresh=False)).get("per_pid") or {})
            units, gpu = await measure_units(fresh=True)
            for u in units:
                SCHED.observe(u.name, u.vram, u.ram)
            if ticks % 10 == 0:
                SCHED.checkpoint()
                auth.KEYS.save_if_dirty()
                save_stats()
            ceiling = max([SCHED.ceiling(u.name) for u in units] or [SCHED.vram_ceiling])  # a big LLM may go higher
            over = (gpu.get("used") or 0) + SCHED.reserved - ceiling  # reservations' room counts as taken
            if over <= 0:  # models loaded past the ceiling on purpose fit by now
                for c in ALL_CATEGORIES:
                    if c.current is not None:
                        c.current.over = False
            over -= sum(u.vram for u in units if u.over)  # one loaded past the ceiling on purpose doesn't count
            if over > 512 * 2**20 and not LOAD_LOCK.locked():
                now = time.monotonic()
                idle = sorted((u for u in units if not u.inflight and SCHED.rank(u.name, now) == (-1, False)),
                              key=lambda u: SCHED.last_used.get(u.name, 0))
                chosen, freed = [], 0
                for u in idle:
                    if freed >= over:
                        break
                    chosen.append(u)
                    freed += u.vram
                if chosen:
                    async with LOAD_LOCK:
                        await evict(chosen, f"GPU use is {over / scheduler.GB:.1f} GB over the ceiling")
            await relieve_ram(units)
        except Exception as e:
            log(f"monitor: {e!r}")


async def relieve_ram(units: list[Unit]) -> None:
    """When available RAM falls below budget.ram_low (something outside Memorize, or a worker that grew), unload idle
    models, the biggest RAM users first, before the system has to swap. Models in use or in an active set stay."""
    if psutil is None or LOAD_LOCK.locked():
        return
    short = SCHED.ram_low - psutil.virtual_memory().available
    if short <= 0:
        return
    now = time.monotonic()
    idle = sorted((u for u in units if not u.inflight and u.ram > 256 * 2**20 and SCHED.rank(u.name, now) == (-1, False)),
                  key=lambda u: -u.ram)
    chosen, freed = [], 0
    for u in idle:
        if freed >= short:
            break
        chosen.append(u)
        freed += u.ram
    if chosen:
        async with LOAD_LOCK:
            await evict(chosen, f"RAM is low ({psutil.virtual_memory().available / scheduler.GB:.1f} GB available)")


def room_for(r: reserve.Reservation, units: list[Unit], short: int, what: str) -> list[Unit]:
    """What to unload or take back so `short` more bytes fit for reservation `r`, at its priority: below max, only
    idle models, ones of lower-priority sets and lower reservations, never a live set or a model with requests in
    flight; max takes whatever it must (a failed request is better than, say, a stream that can't start). 409, with
    nothing changed, when that isn't enough."""
    if short <= 0:
        return []
    mine = SCHED.reserve_priority[r.level]
    now = time.monotonic()
    candidates, blockers = [], []
    for u in units:
        if u.name == f"reservation {r.name}":
            continue
        if u.external is not None:
            (candidates if u.external < mine else blockers).append((1, u.inflight > 0, u.external, -u.vram, u))
            continue
        defend, protected = SCHED.rank(u.name, now)
        if r.level == "max" or (not u.inflight and not protected and defend < mine):
            candidates.append((0, u.inflight > 0, defend, -u.vram, u))
        else:
            blockers.append((0, 0, 0, 0, u))
    candidates.sort(key=lambda c: (c[1], c[2], c[0], c[3]))
    chosen, freed = [], 0
    for *_, u in candidates:
        if freed >= short:
            break
        chosen.append(u)
        freed += u.vram
    if freed < short:
        who = ", ".join(u.name for *_, u in blockers) or "nothing Memorize could unload"
        reason = (f"{what} at priority {r.level} doesn't fit: {(short - freed) / scheduler.GB:.1f} GB short. "
                  f"In use or higher priority: {who}")
        SCHED.log("refused", f"reservation {r.name}", reason)
        raise HTTPException(409, reason)
    return chosen


def describe(r: reserve.Reservation) -> str:
    return (f"its use + {r.headroom / scheduler.GB:.1f} GB, at least {r.initial / scheduler.GB:.1f} GB while starting"
            if r.dynamic else f"{r.size / scheduler.GB:.1f} GB")


async def reserve_vram(r: reserve.Reservation) -> list[str]:
    """Admit a VRAM reservation (replacing one of the same name, which stays if this one is refused): free its room
    under the ceiling (room_for) or refuse it (409). Returns what was unloaded or taken back."""
    async with LOAD_LOCK:
        units, gpu = await measure_units(reservations=True)
        per = gpu.get("per_pid") or {}
        await r.poll()
        r.base = r.peak = r.usage(per)
        r.last_growth = time.time()
        short = (gpu.get("used") or 0) + RESERVE.room(per, skip=r.name) + r.room(per) - SCHED.vram_ceiling
        chosen = room_for(r, units, short, f"{r.room(per) / scheduler.GB:.1f} GB")
        await evict(chosen, f"{r.room(per) / scheduler.GB:.1f} GB of VRAM reserved for {r.name} ({r.level})")
        RESERVE.put(r)
    SCHED.log("reserved", f"reservation {r.name}", f"{describe(r)}, priority {r.level}")
    log(f"VRAM reservation {r.name}: {describe(r)} at {r.level}"
        + (f" (pid {r.pid})" if r.pid else "") + (f", unloaded {', '.join(u.name for u in chosen)}" if chosen else ""))
    return [u.name for u in chosen]


async def resize_reservation(r: reserve.Reservation, size: int | None = None, initial: int | None = None,
                             headroom: int | None = None) -> list[str]:
    """Change a held reservation in place: its size (fixed), or its headroom or initial size (dynamic; a new initial
    starts the initial phase again from the program's use now). More room is admitted like a new reservation at its
    priority, or refused (409) leaving it as it was; less is given back at once. Returns what was unloaded."""
    async with LOAD_LOCK:
        if RESERVE.items.get(r.name) is not r or r.state != "held":
            raise HTTPException(409, f"the reservation {r.name} is being taken back")
        units, gpu = await measure_units(reservations=True)
        per = gpu.get("per_pid") or {}
        trial = dataclasses.replace(r)
        trial.reported = r.reported
        if size is not None:
            trial.size = size
        if headroom is not None:
            trial.headroom = headroom
        if initial is not None:
            trial.initial, trial.since = initial, time.time()
            trial.base = trial.peak = trial.usage(per)
            trial.last_growth = time.time()
        before, after = r.room(per), trial.room(per)
        short = (gpu.get("used") or 0) + RESERVE.room(per) - before + after - SCHED.vram_ceiling
        chosen = room_for(r, units, short if after > before else 0, f"{(after - before) / scheduler.GB:.1f} GB more")
        await evict(chosen, f"{(after - before) / scheduler.GB:.1f} GB more VRAM for {r.name} ({r.level})")
        for f in ("size", "headroom", "initial", "since", "base", "peak", "last_growth"):
            setattr(r, f, getattr(trial, f))
        RESERVE.save()
    change = f"{before / scheduler.GB:.2f} -> {after / scheduler.GB:.2f} GB kept free"
    SCHED.log("resized", f"reservation {r.name}", f"{describe(r)}: {change}")
    log(f"VRAM reservation {r.name} resized: {describe(r)} ({change})"
        + (f", unloaded {', '.join(u.name for u in chosen)}" if chosen else ""))
    return [u.name for u in chosen]


async def reclaim(r: reserve.Reservation, why: str, force: bool = False) -> None:
    """Take a reservation back: its release method first, and after grace_s (or straight away with force) its kill
    method. Done once the reservation is lifted, its program exits or gives back what it took under it."""
    if r.state != "held":  # already on its way out: wait for that instead
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(r.gone.wait(), r.grace_s + 15)
        return

    async def done(timeout: float) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if r.gone.is_set() or not r.alive():
                return True
            per = (await GPU.read(fresh=True)).get("per_pid") or {}
            if r.pid is not None and per and r.usage(per) <= r.base:
                return True  # it gave back what it took under the reservation (only known with per-process readings)
            await asyncio.sleep(0.5)
        return r.gone.is_set() or not r.alive()

    if not force and r.release:
        r.state = "releasing"
        log(f"VRAM reservation {r.name}: asking for it back ({why})")
        if r.release != {"drop": True}:
            await reserve.run_method(r, r.release, "release", why, log)
        if r.release == {"drop": True} or await done(r.grace_s):
            RESERVE.drop(r.name, f"released ({why})")
            return
    if r.kill:
        r.state = "killing"
        log(f"VRAM reservation {r.name}: killing it ({why})")
        await reserve.run_method(r, r.kill, "kill", why, log)
        if r.pid is not None and not await done(10) and r.kill != {"signal": "KILL"}:
            await reserve.run_method(r, {"signal": "KILL"}, "kill", why, log)  # it didn't stop: no more asking
            await done(5)
    RESERVE.drop(r.name, f"taken back ({why})" if r.kill or r.release else f"dropped ({why})")


async def idle_reaper() -> None:
    while True:
        await asyncio.sleep(10)
        with contextlib.suppress(OSError):
            heartbeat()  # tells the workers' guards Memorize is still here
        for cat in ALL_CATEGORIES:
            w = cat.current
            if w and w.inflight == 0 and w.unload_in() == 0:
                log(f"{w.name} idle for {w.ttl:.0f}s, unloading")
                SCHED.log("unloaded", w.name, f"idle for {w.ttl / 60:.0f} min")
                await cat.unload(f"idle for {w.ttl:.0f}s")


# --------------------------------------------------------------------------- #
# Workers that survive a restart (Linux with a systemd user session): each runs as its own systemd service
# (machine.spawn_service), so restarting Memorize leaves it loaded. workers.json lists them; at start Memorize adopts
# the ones that still match their config and answer, and stops the rest. A worker whose Memorize is gone for good
# stops by itself after `grace` seconds without a heartbeat, so nothing orphaned holds VRAM for long.
# --------------------------------------------------------------------------- #
_keep_cfg = RAW_CONFIG.get("keepWorkers") or {}
KEEP_ENABLED = bool(_keep_cfg.get("enabled", True))
KEEP_GRACE = float(_keep_cfg.get("grace", 300))
WORKER_FILES = STATE / "workers"
HEARTBEAT = WORKER_FILES / "heartbeat"
KEPT: dict[str, dict[str, Any]] = {}  # unit -> {slot, model, port, pid, fingerprint, started, load_s}


def keep_workers() -> bool:
    return KEEP_ENABLED and machine.scopes_available()


def heartbeat() -> None:
    WORKER_FILES.mkdir(parents=True, exist_ok=True)
    HEARTBEAT.touch()


def save_kept() -> None:
    SCHED._write("workers.json", KEPT)


def keep(cat: Category, w: Worker) -> None:
    KEPT[w.unit] = {"slot": cat.name, "model": w.name, "port": w.port, "pid": w.proc.pid if w.proc else 0,
                    "fingerprint": fingerprint(w.cfg), "started": time.time(), "load_s": round(w.load_s, 1)}
    save_kept()


async def adopt_workers() -> None:
    """At start: take over the workers the last run left running, when they still match their config and answer."""
    heartbeat()
    try:
        saved = json.loads((STATE / "workers.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    slots = {c.name: c for c in ALL_CATEGORIES}
    for unit, k in saved.items():
        cat = slots.get(k.get("slot", ""))
        cfg = cat.models.get(k.get("model", "")) if cat else None
        svc = await asyncio.to_thread(machine.find_service, unit)
        why = ("it is gone" if svc is None
               else "its model is no longer configured" if cat is None or cfg is None
               else "keepWorkers is off" if not keep_workers()
               else "its config or code changed" if fingerprint(cfg) != k.get("fingerprint")
               else "its slot is taken" if cat.current is not None
               else "")
        if not why:
            assert cat is not None and cfg is not None and svc is not None
            w = Worker(cfg, port=int(k["port"]))
            try:
                if (await client.get(w.base + cfg.health, timeout=5)).status_code != 200:
                    why = "it isn't healthy"
            except httpx.HTTPError:
                why = "it doesn't answer"
        if why:
            log(f"not adopting {k.get('model')} from the last run: {why}")
            if svc is not None:
                machine.stop(svc)
                try:
                    await asyncio.to_thread(svc.wait, 10)
                except subprocess.TimeoutExpired:
                    machine.stop(svc, force=True)
            for ext in (".log", ".json"):
                with contextlib.suppress(OSError):
                    os.remove(WORKER_FILES / (unit.removesuffix(".service") + ext))
            continue
        now = time.monotonic()
        w.proc = svc
        w.started_at = now - max(0.0, time.time() - float(k.get("started", time.time())))
        w.load_s = float(k.get("load_s", 0))
        w.tail = asyncio.create_task(machine.tail(w.files + ".log", from_end=True))
        cat.current = w
        KEPT[unit] = {**k, "pid": svc.pid}
        SCHED.loaded(w.name, 0)
        SCHED.touch(w.name)
        log(f"adopted {cat.name}:{w.name} from the last run (port {w.port}, pid {svc.pid})")
        SCHED.log("adopted", w.name, "left running by the last run")
    save_kept()


async def leave_workers(why: str) -> None:
    """At shutdown: unload the workers that can't outlive Memorize, leave the others for the next start."""
    left = []
    for cat in ALL_CATEGORIES:
        w = cat.current
        if w is not None and isinstance(w.proc, machine.Service) and w.alive() and not w.error:
            if w.tail is not None:
                w.tail.cancel()
            left.append(w.name)
        else:
            await cat.unload(why)
    if left:
        log(f"leaving {', '.join(left)} running for the next start (they stop by themselves after {KEEP_GRACE:.0f}s"
            " without Memorize)")


async def preload() -> None:
    for name in RAW_CONFIG.get("preload") or []:
        group = next((g for g in CATEGORIES.values() if name in g.models), None)
        if group is None:
            log(f"preload: unknown model {name}")
            continue
        try:
            async with group.use(name):
                pass
        except Exception as e:
            log(f"preload of {name} failed: {getattr(e, 'detail', e)}")


# --------------------------------------------------------------------------- #
# Config reload: config.yaml and the files it includes are watched, and a change is applied as soon as it loads. Loaded
# workers keep running on what they were started with (the web UI marks those whose launch settings changed); the
# next load uses the new config. A model that is gone unloads once its requests are done. A config that doesn't load
# is reported and the last good one stays. The settings below are read only at start and need a restart.
# --------------------------------------------------------------------------- #
RESTART_KEYS = ("listen", "cors", "keepWorkers", "keepWarm", "converse")
CONFIG_STATE: dict[str, Any] = {"loaded_at": time.time(), "error": None, "restart": []}
_STARTED_WITH = {k: copy.deepcopy(RAW_CONFIG.get(k)) for k in RESTART_KEYS}
_RETIRING: list[Category] = []  # slots whose models left the config, kept until their worker has unloaded
_retire_tasks: dict[str, asyncio.Task] = {}


def config_stamp() -> tuple:
    """The size and time of config.yaml and its includes, to notice a change."""
    out = []
    for f in [CONFIG_PATH, *(CONFIG_PATH.parent / inc for inc in RAW_CONFIG.get("include") or [])]:
        try:
            st = f.stat()
            out.append((str(f), st.st_size, st.st_mtime_ns))
        except OSError:
            out.append((str(f), None, None))
    return tuple(out)


def _merge(old: Category | None, new: Category) -> Category:
    """The slot with its new models, keeping the old object (its loaded worker, lock and load errors) if there was one."""
    if old is None:
        return new
    old.models, old.default, old.lookup, old.swap_wait = new.models, new.default, new.lookup, new.swap_wait
    return old


async def _retire(cat: Category) -> None:
    """Unload a worker whose model left the config, once its requests are done (a load under way finishes first)."""
    try:
        async with cat.lock:
            pass
        w = cat.current
        if w is not None and w.inflight:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(w.idle.wait(), 600)
        if cat.current is w and w is not None and (cat in _RETIRING or w.name not in cat.models):
            SCHED.log("unloaded", w.name, "removed from the config")
            await cat.unload("removed from the config")
    finally:
        _retire_tasks.pop(cat.name, None)
        if cat in _RETIRING and cat.current is None:
            _RETIRING.remove(cat)
            ALL_CATEGORIES.remove(cat)


def reload_config(why: str = "config changed") -> dict[str, Any]:
    """Load the config again and apply it in place (modules hold the group objects). Returns CONFIG_STATE."""
    try:
        groups, post, raw = load_config(CONFIG_PATH)
        Scheduler.configure(object.__new__(Scheduler), raw)  # check the budget and sets before changing anything
    except Exception as e:
        CONFIG_STATE["error"] = f"{type(e).__name__}: {e}"
        log(f"config not reloaded ({why}), keeping the last one: {CONFIG_STATE['error']}")
        return CONFIG_STATE
    old = {c.name: c for c in ALL_CATEGORIES}
    for g, new in groups.items():
        slots = {s: _merge(old.pop(c.name, None), c) for s, c in new.slots.items()}
        Group.__init__(CATEGORIES[g], g, slots, new.default)
    kept = {n: _merge(old.pop(c.name, None), c) for n, c in post.items()}
    POST.clear()
    POST.update(kept)
    _RETIRING[:] = [c for c in old.values() if c.current is not None or c.loading]
    ALL_CATEGORIES[:] = [*(c for g in CATEGORIES.values() for c in g.slots.values()), *POST.values(), *_RETIRING]
    for cat in ALL_CATEGORIES:
        w = cat.current
        if w is None:
            continue
        if cat in _RETIRING or w.name not in cat.models:
            if cat.name not in _retire_tasks:
                _retire_tasks[cat.name] = asyncio.create_task(_retire(cat))
        elif w.name not in SCHED.timers and w.ttl != cat.models[w.name].ttl:
            w.set_ttl(cat.models[w.name].ttl)  # the idle timer is Memorize's own: it applies to a loaded worker too
    restart = [k for k in RESTART_KEYS if raw.get(k) != _STARTED_WITH[k]]
    SCHED.configure(raw)
    RAW_CONFIG.clear()
    RAW_CONFIG.update(raw)
    CONFIG_STATE.update(loaded_at=time.time(), error=None, restart=restart)
    models = sum(len(g.models) for g in CATEGORIES.values()) + len(POST)
    log(f"config reloaded ({why}): {models} models" + (f"; restart to apply {', '.join(restart)}" if restart else ""))
    return CONFIG_STATE


async def watch_config() -> None:
    """Reload the config when config.yaml or an included file changes (checked every 2 s). A save caught half-written
    fails to load and is reported; the finished save changes the file again and loads."""
    seen = config_stamp()
    while True:
        await asyncio.sleep(2)
        now = config_stamp()
        if now != seen:
            seen = now
            reload_config()


# --------------------------------------------------------------------------- #
# Keep-warm: the GPU drops to idle clocks a few seconds after a request, and the next request then
# runs slowly until it clocks back up (VoxCPM2's first audio: ~330 ms instead of ~100 ms). While a
# conversation is active (a speech request in the last `duration` seconds, an STT stream or a
# conversation open), gpu_warmer.py keeps the clocks up, paused while any GPU model works.
# --------------------------------------------------------------------------- #
_warm_cfg = RAW_CONFIG.get("keepWarm") or {}
WARM_ENABLED = bool(_warm_cfg.get("enabled", True))
WARM_FOR = float(_warm_cfg.get("duration", 30))
WARMER = machine.GpuWarmer()
warm_until = 0.0
gpu_busy = 0  # GPU requests and loads in flight: the warmer is paused while there are any


def note_activity() -> None:
    global warm_until
    warm_until = max(warm_until, time.monotonic() + WARM_FOR)


def uses_gpu(name: str) -> bool:
    return SCHED.footprint(name)[0] >= 0.2 * scheduler.GB  # CPU models (moonshine, *-cpu) don't pause the warmer


def tts_on_gpu() -> bool:
    """A TTS model is loaded on the GPU: the one whose first audio the slow clocks delay (~330 ms instead of ~100 ms).
    For other models a slower first request doesn't matter enough to keep the warmer's CUDA context (~250 MB)."""
    return any(c.current is not None and uses_gpu(c.current.name) for c in TTS.slots.values())


def should_warm() -> bool:
    return WARM_ENABLED and gpu_busy == 0 and time.monotonic() < warm_until and tts_on_gpu()


@contextlib.contextmanager
def gpu_work(name: str):
    """Marks GPU work for `name` (a request or a load): the warmer pauses at once and resumes when all work is done."""
    global gpu_busy
    if not uses_gpu(name):
        yield
        return
    gpu_busy += 1
    WARMER.set(False)
    try:
        yield
    finally:
        gpu_busy -= 1
        if gpu_busy == 0:
            WARMER.set(should_warm())


async def keep_warm() -> None:
    while True:
        await asyncio.sleep(0.5)
        if any(c.current is not None and c.current.inflight for c in (STT, TTS)):
            note_activity()  # a live STT stream (user talking) or a reply in progress
        if WARMER.alive() and not tts_on_gpu():  # its CUDA context holds VRAM even while paused
            log("GPU warmer stopped: no TTS model on the GPU")
            WARMER.stop()
            continue
        if should_warm() and not WARMER.alive():
            if not await asyncio.to_thread(WARMER.ensure):
                continue
        WARMER.set(should_warm())


# --------------------------------------------------------------------------- #
# Stats (web UI), kept in state/stats.json across restarts with the recent requests and scheduler decisions
# --------------------------------------------------------------------------- #
_saved = SCHED._read("stats.json", {})
STATS: dict[str, dict[str, Any]] = {}
RECENT: collections.deque = collections.deque(_saved.get("recent") or [], maxlen=200)  # last requests, newest first
SCHED.decisions.extend(_saved.get("decisions") or [])
_stats_saved = ""


def stats(name: str) -> dict[str, Any]:
    return STATS.setdefault(name, {"loads": 0, "load_s": None, "requests": 0, "errors": 0, "busy_s": 0.0,
                                   "audio_s": 0.0, "first_sum": 0.0, "first_n": 0, "last_used": None,
                                   "tokens_in": 0, "tokens_out": 0, "gen_ms": 0.0, "gen_tokens": 0})


for _name, _s in (_saved.get("models") or {}).items():
    stats(_name).update(_s)


def save_stats() -> None:
    """Write the stats if they changed since the last save."""
    global _stats_saved
    data = {"models": STATS, "recent": list(RECENT), "decisions": list(SCHED.decisions)}
    text = json.dumps(data, sort_keys=True)
    if text != _stats_saved:
        SCHED._write("stats.json", data)
        _stats_saved = text


def record(name: str, kind: str, ok: bool, start: float, ready: float | None = None, audio_s: float | None = None,
           first_at: float | None = None, size: str = "", error: str | None = None, key: auth.Key | None = None,
           tokens_in: int | None = None, tokens_out: int | None = None, gen_ms: float | None = None) -> None:
    """Times are time.monotonic() values: `start` when the request came in, `ready` when its model was loaded and
    generation began (time before that, e.g. a model load, is reported as the wait), `first_at` the first audio or
    token. gen_ms: the model's own generation time for tokens_out (llama-server timings), for tokens per second."""
    ready = ready or start
    total_s = time.monotonic() - ready
    first_s = None if first_at is None else first_at - ready
    wait_s = ready - start
    s = stats(name)
    s["requests"] += 1
    s["errors"] += 0 if ok else 1
    s["busy_s"] += total_s
    s["audio_s"] += audio_s or 0.0
    s["tokens_in"] += tokens_in or 0
    s["tokens_out"] += tokens_out or 0
    if gen_ms and tokens_out:
        s["gen_ms"] += gen_ms
        s["gen_tokens"] += tokens_out
    if first_s is not None:
        s["first_sum"] += first_s
        s["first_n"] += 1
    s["last_used"] = time.time()
    group = group_of(name)
    if key is not None:
        auth.KEYS.note(key, group or "?", name, ok, tokens_in=tokens_in or 0, tokens_out=tokens_out or 0,
                       audio_s=audio_s or 0.0)
    RECENT.appendleft({"at": time.time(), "model": name, "group": group, "kind": kind, "ok": ok,
                       "total_ms": round(total_s * 1000),
                       "wait_ms": round(wait_s * 1000) if wait_s > 0.05 else None,
                       "first_ms": None if first_s is None else round(first_s * 1000),
                       "audio_s": None if audio_s is None else round(audio_s, 2), "size": size,
                       "tokens_in": tokens_in, "tokens_out": tokens_out,
                       "tok_s": round(tokens_out / gen_ms * 1000, 1) if gen_ms and tokens_out else None,
                       "key": key.name if key is not None else None,
                       "error": (error or "")[:300] or None})


class WorkerError(RuntimeError):
    """A worker answered with an error (as opposed to the client going away)."""


async def note_failure(w: Worker, detail: str) -> None:
    """Mark a worker broken after a failed request, so the next request restarts it: when it lost its GPU (a
    driver reset leaves CUDA processes running but useless) or stopped answering. Ordinary errors (a bad
    voice, say) don't count: they say nothing about the worker, and a reload can take a minute."""
    if w.proc is None:  # stopped on purpose (an unload or swap) while the request ran: its stop line says why
        return
    broken = "cuda" in detail.lower() or not w.alive()
    if not broken:
        try:
            broken = (await client.get(w.base + w.cfg.health, timeout=3)).status_code != 200
        except httpx.HTTPError:
            broken = True
    if broken:
        w.error = detail[:300]
        log(f"{w.name} marked broken: {w.error}")
