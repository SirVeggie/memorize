"""Audio gateway: one front door for speech-to-text and text-to-speech models.

Works like llama-swap. config.yaml lists the models in two categories (stt, tts).
Each model is its own worker process (own venv). The gateway keeps at most one
worker per category running and swaps to whichever model was requested last.

Endpoints (auth: "Authorization: Bearer <AUDIO_API_KEY>", or ?token= on WebSockets):
  GET  /health                         no auth; loaded model per category
  GET  /running                        loaded workers, ports, idle time
  POST /unload                         stop all workers (?category=stt|tts for one)
  GET  /stt/v1/models                  configured STT models
  POST /stt/v1/audio/transcriptions    OpenAI-compatible multipart upload
  WS   /stt/v1/stream                  live PCM16 streaming (see stt/moonshine/server.py)
  GET  /tts/v1/models                  configured TTS models
  GET  /tts/v1/audio/voices?model=     voices of a TTS model
  POST /tts/v1/audio/speech            OpenAI-compatible JSON; "stream": true streams audio
  WS   /tts/v1/stream                  text in as it arrives (LLM tokens), audio out (see README.md)

Pick a model with "model" (form field, JSON field, or ?model= on the WebSocket).
A missing or unknown model uses the one already loaded, else the category default.
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import io
import logging
import os
import re
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import urlencode

import av
import httpx
import numpy as np
import uvicorn
import websockets
import yaml
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict
from starlette.applications import Starlette
from starlette.routing import Route

HERE = Path(__file__).resolve().parent


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"'))


load_env_file(HERE / ".env")
API_KEY = os.environ.get("AUDIO_API_KEY", "").strip() or None
CONFIG_PATH = Path(os.environ.get("AUDIO_CONFIG", HERE / "config.yaml"))


def log(msg: str) -> None:
    print(f"[gateway] {msg}", flush=True)


import scheduler  # noqa: E402
from machine import GPU, JOB, process_tree, psutil, ram_of  # noqa: E402
from scheduler import Scheduler, Unit  # noqa: E402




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
    # TTS only: how the gateway hands text to the model. See CHUNKERS.
    #   sentence  the gateway splits text into sentences and streams each one as it is done
    #   native    the model streams by itself; the gateway passes the whole text in one piece
    streaming: str = "sentence"
    # TTS only: the voice list, served without loading the model.
    #   voices      fixed voice names
    #   voices_dir  folder whose *.wav file names are added as voices (read on every request)
    # With neither set, the gateway asks the worker, which loads the model.
    voices: list[str] | None = None
    voices_dir: Path | None = None
    default_voice: str | None = None
    # TTS only: tags like [whispering] that set a style. Once used, a style tag is repeated on the
    # following chunks until another style tag or [normal]. See carry_styles.
    style_tags: list[str] = field(default_factory=list)
    sound_tags: list[str] = field(default_factory=list)  # one-off tags like [laugh]; listed only
    # For clients: free-form capability flags (e.g. speed, cloning) and a Markdown guide file,
    # read on every request so it can be edited without a restart.
    features: dict[str, Any] = field(default_factory=dict)
    guide: Path | None = None
    # Variants: `base` names another model whose worker this one shares (no reload when switching
    # between them); everything not set on the variant comes from the base. `post` names a post
    # processor from the config's `post:` section that the audio is run through (e.g. lavasr).
    base: str | None = None
    post: str | None = None
    keep_warm: bool = True  # TTS: allow the keep-warm pings (off for CPU models, where they only cost CPU)
    # TTS: cut the text at style tags and [normal] mid-chunk, for workers that apply a style per generation
    # (Zonos, VoxCPM2) rather than inline (Chatterbox reads tags as tokens inside one generation).
    split_at_styles: bool = False
    # TTS: any bracketed text is a style tag (not only style_tags), e.g. [warm, teasing, a little smug] for VoxCPM2.
    free_form_styles: bool = False
    # The model to use instead when this one doesn't fit in memory (e.g. its CPU variant). See scheduler.py.
    fallback: str | None = None


STREAMING_MODES = ("sentence", "native")


class Worker:
    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self.name = cfg.name
        self.port = free_port()
        self.proc: subprocess.Popen | None = None
        self.inflight = 0
        self.idle = asyncio.Event()
        self.idle.set()
        self.last_used = time.monotonic()
        self.started_at = 0.0
        self.load_s = 0.0
        self.ttl = cfg.ttl  # idle seconds before unloading; the web UI can change it for this load
        self.error: str | None = None  # last request failure; the next request restarts the worker

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    async def start(self, client: httpx.AsyncClient) -> None:
        cfg = self.cfg
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PORT": str(self.port)}
        env.update({k: expand(v, self.port) for k, v in cfg.env.items()})
        cmd = [expand(part, self.port) for part in cfg.cmd]
        exe = Path(cmd[0])
        if not exe.is_absolute() and (cfg.cwd / exe).exists():
            cmd[0] = str((cfg.cwd / exe).resolve())
        log(f"starting {cfg.category}:{self.name} on port {self.port}")
        started = time.monotonic()
        self.proc = subprocess.Popen(cmd, cwd=cfg.cwd, env=env)
        JOB.add(self.proc)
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
        await self.stop()
        raise RuntimeError(f"{self.name} did not become healthy within {cfg.start_timeout:.0f}s")

    async def stop(self) -> None:
        if self.proc is None:
            return
        proc, self.proc = self.proc, None
        SCHED.unloaded(self.name)
        if proc.poll() is None:
            log(f"stopping {self.cfg.category}:{self.name}")
            proc.terminate()
            try:
                await asyncio.to_thread(proc.wait, 10)
            except subprocess.TimeoutExpired:
                proc.kill()
                await asyncio.to_thread(proc.wait)


class Category:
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

    async def _ensure(self, name: str, client: httpx.AsyncClient) -> Worker:
        async with self.lock:
            cur = self.current
            if cur is not None and cur.name == name and cur.alive() and not cur.error:
                return cur
            if cur is not None:
                if cur.error:
                    log(f"restarting {cur.name} after a failed request: {cur.error}")
                elif cur.inflight and cur.alive():
                    log(f"waiting for {cur.inflight} request(s) on {cur.name} before swapping to {name}")
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(cur.idle.wait(), self.swap_wait)
                await cur.stop()
                self.current = None
            worker = Worker(self.models[name])
            self.loading = name
            try:
                await worker.start(client)
            except Exception as e:
                await worker.stop()
                self.load_error[name] = str(e)
                raise HTTPException(503, f"could not load {name}: {e}") from e
            finally:
                self.loading = None
            self.load_error.pop(name, None)
            SCHED.loaded(name, worker.load_s)
            stats(name)["loads"] += 1
            stats(name)["load_s"] = round(worker.load_s, 1)
            self.current = worker
            return worker

    @contextlib.asynccontextmanager
    async def use(self, requested: str | None, client: httpx.AsyncClient):
        """Hold the worker for `requested` (a model, alias or variant). Variants share their base's worker."""
        name = self.worker_name(self.resolve(requested))
        while True:
            worker = await self._ensure(name, client)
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

    async def unload(self) -> None:
        async with self.lock:
            if self.current is not None:
                await self.current.stop()
                self.current = None


class Group:
    """All stt or tts models, spread over slots (a model's `slot` setting, default the category name). Models in
    one slot swap like llama-swap; each slot keeps its own model loaded, so different slots stay up side by side.
    Has the same interface as Category; a request without a known model goes to the default model's slot."""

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
        """The loaded worker of the default model's slot."""
        return self.main.current if self.main else None

    def resolve(self, requested: str | None) -> str:
        if requested and requested.lower() in self.lookup:
            return self.lookup[requested.lower()]
        if self.main is None:
            raise HTTPException(503, f"no {self.name} models configured")
        return self.main.resolve(None)

    def worker_name(self, name: str) -> str:
        return self.slot_of[name].worker_name(name)

    def is_loaded(self, name: str) -> bool:
        return self.slot_of[name].is_loaded(name)

    def loaded(self) -> list[str]:
        return [c.current.name for c in self.slots.values() if c.current is not None]

    @contextlib.asynccontextmanager
    async def use(self, requested: str | None, client: httpx.AsyncClient):
        """Like Category.use, but a model that isn't loaded is admitted by the scheduler first: it may evict other
        models, run on its fallback instead, or be refused (503)."""
        name = self.resolve(requested)
        slot = self.slot_of[name]
        fb = self.models[name].fallback
        if (not slot.is_loaded(name) and fb in self.models and self.slot_of[fb].is_loaded(fb)
                and time.monotonic() < FALLBACK_RETRY.get(name, 0)):
            name, slot = fb, self.slot_of[fb]  # on the fallback; the preferred model is retried now and then
        elif not slot.is_loaded(name) or (slot.current is not None and (slot.current.error or not slot.current.alive())):
            name = await admit_model(self, name)
            slot = self.slot_of[name]
        start_warm(name)
        async with slot.use(name, client) as w:
            yield w

    async def unload(self) -> None:
        for c in self.slots.values():
            await c.unload()


GROUPS = ("stt", "tts", "llm", "embed")  # llm: llama-server workers; embed: embedding servers (both behind fronts)


def load_config(path: Path) -> tuple[dict[str, Group], dict[str, Category], dict[str, Any]]:
    """Returns the stt/tts categories, the post processors (one single-model category each) and the raw config."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = path.parent
    swap_wait = float(raw.get("swapWait", 30))
    post_names = set((raw.get("post") or {}).keys())

    def build(cat: str, name: str, m: dict) -> ModelConfig:
        cmd = m["cmd"]
        if isinstance(cmd, str):
            cmd = cmd.split()
        streaming = str(m.get("streaming", "sentence")).lower()
        if cat == "tts" and streaming not in STREAMING_MODES:
            raise ValueError(f"{name}: streaming must be one of {', '.join(STREAMING_MODES)}")
        if m.get("post") and m["post"] not in post_names:
            raise ValueError(f"{name}: post processor '{m['post']}' is not in the post: section")
        return ModelConfig(
                name=name,
                category=cat,
                cmd=[str(c) for c in cmd],
                cwd=(base / m.get("cwd", ".")).resolve(),
                env={str(k): str(v) for k, v in (m.get("env") or {}).items()},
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
                sound_tags=[str(t).strip("[] ").lower() for t in (m.get("soundTags") or [])],
                features=dict(m.get("features") or {}),
                guide=(base / m["guide"]).resolve() if m.get("guide") else None,
                base=m.get("base"),
                post=m.get("post"),
                keep_warm=bool(m.get("keepWarm", True)),
                split_at_styles=bool(m.get("splitAtStyles", False)),
                free_form_styles=bool(m.get("freeFormStyles", False)),
                fallback=m.get("fallback"),
            )

    categories: dict[str, Group] = {}
    for cat in GROUPS:
        section = raw.get(cat) or {}
        raw_models = section.get("models") or {}
        by_slot: dict[str, dict[str, ModelConfig]] = {}
        for name, m in raw_models.items():
            if m.get("base"):
                parent = raw_models.get(m["base"])
                if parent is None or parent.get("base"):
                    raise ValueError(f"{name}: base '{m['base']}' must be a non-variant model in {cat}")
                # Inherit everything from the base except its names (so also its slot: they share a worker).
                m = {**{k: v for k, v in parent.items() if k != "aliases"}, **m}
            slot = str(m.get("slot") or cat)
            by_slot.setdefault(slot, {})[name] = build(cat, name, m)
        default = section.get("default")
        slots = {slot: Category(cat if slot == cat else f"{cat}:{slot}", models,
                                default if default in models else None, swap_wait)
                 for slot, models in by_slot.items()}
        categories[cat] = Group(cat, slots, default)

    post: dict[str, Category] = {}
    for name, m in (raw.get("post") or {}).items():
        post[name] = Category(f"post:{name}", {name: build("post", name, m)}, name, swap_wait)
    return categories, post, raw


CATEGORIES, POST, RAW_CONFIG = load_config(CONFIG_PATH)
STT = CATEGORIES["stt"]
TTS = CATEGORIES["tts"]
LLM = CATEGORIES["llm"]
EMBED = CATEGORIES["embed"]
ALL_CATEGORIES = [*(c for g in CATEGORIES.values() for c in g.slots.values()), *POST.values()]


def category_of(name: str) -> Category | None:
    """The slot (or post processor) that serves model `name`."""
    return next((c for c in ALL_CATEGORIES if name in c.models), None)


# --------------------------------------------------------------------------- #
# Memory scheduling (scheduler.py decides; this part measures, loads and evicts)
# --------------------------------------------------------------------------- #
SCHED = Scheduler(RAW_CONFIG, HERE / "state")
LOAD_LOCK = asyncio.Lock()  # one load at a time: parallel loads were slow here, and it keeps measurements clean


class LlamaSwap:
    """llama-swap behind the LLM front: the gateway can't start its models one by one, but it can see which one runs,
    measure it, make room before a request reaches it, and unload it. One model at a time (its default group)."""

    SLOT = "llama-swap"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.url = str(cfg.get("upstream", "http://127.0.0.1:1233")).rstrip("/")
        self.config_path = (HERE / cfg["config"]).resolve() if cfg.get("config") else None
        self.cwd = (HERE / str(cfg.get("cwd", ".."))).resolve()  # llama-swap's working directory: relative model paths
        self.keys: list[str] = []
        self.models: dict[str, tuple[int, int]] = {}  # name -> (vram, ram) estimated from its files
        self.current: str | None = None
        self.state = "stopped"
        self.vram = 0
        self.ram = 0
        self.inflight: collections.Counter = collections.Counter()
        self.pid: int | None = None
        self._read_config()

    def _read_config(self) -> None:
        if self.config_path is None or not self.config_path.is_file():
            return
        raw = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
        self.keys = [str(k) for k in raw.get("apiKeys") or []]
        macros = {str(k): str(v) for k, v in (raw.get("macros") or {}).items()}
        root = self.cwd
        for name, m in (raw.get("models") or {}).items():
            local = {**macros, **{str(k): str(v) for k, v in (m.get("macros") or {}).items()}}
            cmd = str(m.get("cmd", ""))
            for _ in range(6):  # macros may use other macros
                cmd = re.sub(r"\$\{(\w+)\}", lambda x: local.get(x.group(1), x.group(0)), cmd)
            files = re.findall(r"(--mmproj|--model-draft|-md|-m|--model)\s+\"?([^\s\"]+\.gguf)", cmd)
            vram = 0
            for flag, f in files:
                p = Path(f) if Path(f).is_absolute() else root / f
                size = p.stat().st_size if p.is_file() else 0
                if flag == "--mmproj" and "--no-mmproj-offload" in cmd:
                    continue
                vram += size
            ctx = re.search(r"(?:-c|--ctx-size)\s+(\d+)", cmd)
            vram += int((0.6 + (int(ctx.group(1)) if ctx else 8192) / 32000 * 0.9) * scheduler.GB)  # KV cache etc.
            self.models[name] = (vram, int(1.5 * scheduler.GB))

    def knows(self, model: str) -> bool:
        return model in self.models

    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.keys[0]}"} if self.keys else {}

    def busy(self) -> int:
        return sum(self.inflight.values())

    def tree(self) -> list[int]:
        if self.pid is None or psutil is None or not psutil.pid_exists(self.pid):
            self.pid = None
            if psutil is not None:
                for p in psutil.process_iter(["name"]):
                    if (p.info.get("name") or "").lower().startswith("llama-swap"):
                        self.pid = p.pid
                        break
        return process_tree(self.pid) if self.pid else []

    async def poll(self, gpu: dict[str, Any]) -> None:
        try:
            r = await client.get(self.url + "/running", headers=self.headers(), timeout=3)
            running = r.json().get("running") or []
        except Exception:
            running, self.state = [], "unreachable"
        else:
            self.state = "idle"
        model = None
        for item in running:
            model = item.get("model")
            self.state = str(item.get("state", "ready"))
        if model != self.current:
            if self.current:
                SCHED.unloaded(self.current)
                SCHED.log("unloaded", self.current, "llama-swap stopped it")
            if model:
                SCHED.loaded(model, 0)
            self.current = model
        pids = self.tree()
        per = gpu.get("per_pid") or {}
        self.vram = sum(per.get(p, 0) for p in pids) if model else 0
        self.ram = (ram_of(pids[1:]) or 0) if model else 0
        if model and self.state == "ready":
            SCHED.observe(model, self.vram, self.ram)

    async def ensure(self, model: str) -> None:
        """Load `model` (llama-swap loads on any request to /upstream/<model>/)."""
        t0 = time.monotonic()
        if self.current and self.current != model:
            SCHED.unloaded(self.current)  # llama-swap swaps it out for this one
        r = await client.get(f"{self.url}/upstream/{model}/health", headers=self.headers(), timeout=600)
        if r.status_code >= 400:
            raise HTTPException(503, f"llama-swap could not load {model}: {r.text[:300]}")
        self.current, self.state = model, "ready"
        SCHED.loaded(model, time.monotonic() - t0)

    async def unload(self) -> None:
        if self.current:
            SCHED.unloaded(self.current)
        with contextlib.suppress(Exception):
            await client.get(self.url + "/unload", headers=self.headers(), timeout=30)
        self.current, self.state = None, "idle"


SWAP = LlamaSwap((RAW_CONFIG.get("fronts") or {}).get("llm") or {}) if (RAW_CONFIG.get("fronts") or {}).get("llm") else None
SCHED.estimate = lambda name: SWAP.models.get(name) if SWAP else None


async def measure_units(fresh: bool = True) -> tuple[list[Unit], dict[str, Any]]:
    gpu = await GPU.read(fresh=fresh)
    per = gpu.get("per_pid") or {}
    units = []
    for cat in ALL_CATEGORIES:
        w = cat.current
        if w is None or not w.alive():
            continue
        pids = process_tree(w.proc.pid)
        units.append(Unit(w.name, cat.name, sum(per.get(p, 0) for p in pids), ram_of(pids) or 0, w.inflight, cat.unload))
    if SWAP is not None and SWAP.current:
        units.append(Unit(SWAP.current, LlamaSwap.SLOT, SWAP.vram, SWAP.ram, SWAP.busy(), SWAP.unload))
    return units, gpu


def free_ram() -> int:
    return psutil.virtual_memory().available - SCHED.ram_reserve if psutil is not None else 1 << 50


def model_loaded(model: str) -> bool:
    for group in CATEGORIES.values():
        if model in group.models:
            return group.is_loaded(model)
    if model in POST:
        return POST[model].is_loaded(model)
    return SWAP is not None and SWAP.current == model


async def evict(units: list[Unit], why: str) -> None:
    if not units:
        return
    before = (await GPU.read(fresh=True)).get("used") or 0
    for u in units:
        SCHED.log("evicted", u.name, why)
        log(f"evicting {u.name} ({u.vram / scheduler.GB:.1f} GB): {why}")
        await u.evict()
    expect = before - int(sum(u.vram for u in units) * 0.8)
    for _ in range(20):  # freed memory shows up a moment after the processes exit
        if ((await GPU.read(fresh=True)).get("used") or 0) <= expect:
            break
        await asyncio.sleep(0.5)


Option = tuple[str, str, str, Callable[[], Awaitable[Any]]]  # (requested model, scheduled name, slot, load)


async def admit(options: list[Option], only_idle: bool = False) -> str:
    """Make room for the first option that can load (the requested model, then its fallbacks) and load it, one load at a
    time. Returns the requested-model name that was loaded. Raises 503 when nothing fits (after waiting, if its set
    says so)."""
    first = options[0][1]
    policy = SCHED.policy(first)
    on_full = policy.on_full if policy else "fallback"
    tries = options if on_full in ("fallback", "wait") else options[:1]
    deadline = time.monotonic() + (policy.wait_s if policy is not None and on_full == "wait" else 0)
    while True:
        async with LOAD_LOCK:
            units, gpu = await measure_units()
            used_v, free_r = gpu.get("used") or 0, free_ram()
            reasons = []
            for requested, name, slot, load in tries:
                if model_loaded(name) and not any(c.current is not None and c.current.name == name and c.current.error
                                                  for c in ALL_CATEGORIES):
                    return requested  # e.g. the fallback is already up
                plan = SCHED.plan(name, slot, units, used_v, free_r, only_idle=only_idle)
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


async def admit_model(container: Group | Category, model: str, fallbacks: bool = True, only_idle: bool = False) -> str:
    """Admit a gateway model (a variant loads its base's worker), trying its fallback chain if it doesn't fit."""
    options: list[Option] = []
    seen = set()
    m: str | None = model
    while m and m not in seen and m in container.models:
        seen.add(m)
        slot = container.slot_of[m] if isinstance(container, Group) else container
        wn = slot.worker_name(m)
        options.append((m, wn, slot.name, (lambda s=slot, w=wn: s._ensure(w, client))))
        m = container.models[m].fallback if fallbacks else None
    chosen = await admit(options, only_idle=only_idle)
    if chosen != model:
        FALLBACK_RETRY[model] = time.monotonic() + 60
    return chosen


async def admit_swap(model: str, only_idle: bool = False) -> None:
    await admit([(model, model, LlamaSwap.SLOT, lambda: SWAP.ensure(model))], only_idle=only_idle)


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
        for alts in members:
            if any(model_loaded(a) for a in alts if "*" not in a):
                continue
            target = next((a for a in alts if "*" not in a and (any(a in g.models for g in CATEGORIES.values())
                                                                 or (SWAP is not None and SWAP.knows(a)))), None)
            if target is None:
                continue
            try:
                group = next((g for g in CATEGORIES.values() if target in g.models), None)
                if group is not None:
                    await admit_model(group, target, fallbacks=False, only_idle=only_idle)
                else:
                    await admit_swap(target, only_idle=only_idle)
            except HTTPException as e:
                SCHED.log("warm skipped", target, f"for {set_name}: {e.detail}")
    except Exception as e:
        log(f"warming {set_name} failed: {e!r}")
    finally:
        _warming.discard(set_name)


async def monitor() -> None:
    """Measure every loaded model every few seconds (its peak becomes its learned footprint), follow llama-swap, and
    when something outside the gateway (a game, say) pushes use past the ceiling, unload idle models."""
    ticks = 0
    while True:
        await asyncio.sleep(3)
        ticks += 1
        try:
            units, gpu = await measure_units(fresh=True)
            if SWAP is not None:
                await SWAP.poll(gpu)
            for u in units:
                SCHED.observe(u.name, u.vram, u.ram)
            if ticks % 10 == 0:
                SCHED.checkpoint()
            ceiling = max([SCHED.ceiling(u.name) for u in units] or [SCHED.vram_ceiling])  # a big LLM may go higher
            over = (gpu.get("used") or 0) - ceiling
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
        except Exception as e:
            log(f"monitor: {e!r}")


# --------------------------------------------------------------------------- #
# Stats and system metrics (web UI)
# --------------------------------------------------------------------------- #
STATS: dict[str, dict[str, Any]] = {}
RECENT: collections.deque = collections.deque(maxlen=100)  # last requests, newest first


def stats(name: str) -> dict[str, Any]:
    return STATS.setdefault(name, {"loads": 0, "load_s": None, "requests": 0, "errors": 0, "busy_s": 0.0,
                                   "audio_s": 0.0, "first_sum": 0.0, "first_n": 0, "last_used": None})


def record(name: str, kind: str, ok: bool, start: float, ready: float | None = None, audio_s: float | None = None,
           first_at: float | None = None, size: str = "", error: str | None = None) -> None:
    """Times are time.monotonic() values: `start` when the request came in, `ready` when its model was loaded and
    generation began (time before that, e.g. a model load, is reported as the wait), `first_at` the first audio."""
    ready = ready or start
    total_s = time.monotonic() - ready
    first_s = None if first_at is None else first_at - ready
    wait_s = ready - start
    s = stats(name)
    s["requests"] += 1
    s["errors"] += 0 if ok else 1
    s["busy_s"] += total_s
    s["audio_s"] += audio_s or 0.0
    if first_s is not None:
        s["first_sum"] += first_s
        s["first_n"] += 1
    s["last_used"] = time.time()
    RECENT.appendleft({"at": time.time(), "model": name, "kind": kind, "ok": ok, "total_ms": round(total_s * 1000),
                       "wait_ms": round(wait_s * 1000) if wait_s > 0.05 else None,
                       "first_ms": None if first_s is None else round(first_s * 1000),
                       "audio_s": None if audio_s is None else round(audio_s, 2), "size": size,
                       "error": (error or "")[:300] or None})


class WorkerError(RuntimeError):
    """A worker answered with an error (as opposed to the client going away)."""


async def note_failure(w: Worker, detail: str) -> None:
    """Mark a worker broken after a failed request, so the next request restarts it: when it lost its GPU (a
    driver reset leaves CUDA processes running but useless) or stopped answering. Ordinary errors (a bad
    voice, say) don't count: they say nothing about the worker, and a reload can take a minute."""
    broken = "cuda" in detail.lower() or not w.alive()
    if not broken:
        try:
            broken = (await client.get(w.base + w.cfg.health, timeout=3)).status_code != 200
        except httpx.HTTPError:
            broken = True
    if broken:
        w.error = detail[:300]
        log(f"{w.name} marked broken: {w.error}")




# --------------------------------------------------------------------------- #
# Text chunking and audio encoding for TTS
# --------------------------------------------------------------------------- #
SENTENCE_END = re.compile(r"(?<=[.!?…])[\"'”’)\]]*\s+")
CLAUSE_END = re.compile(r"(?<=[,;:—])\s+")


def _pack(parts: list[str], limit: int) -> list[str]:
    out: list[str] = []
    for part in parts:
        if out and len(out[-1]) + 1 + len(part) <= limit:
            out[-1] += " " + part
        else:
            out.append(part)
    return out


def _split_long(sentence: str, limit: int) -> list[str]:
    if len(sentence) <= limit:
        return [sentence]
    pieces: list[str] = []
    for clause in _pack(CLAUSE_END.split(sentence), limit):
        if len(clause) <= limit:
            pieces.append(clause)
        else:
            pieces.extend(_pack(clause.split(), limit))
    return pieces


# A period after these doesn't end a sentence ("Main St. is", "Dr. Smith"), nor after a single initial ("J. R.").
ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "mt", "ave", "e.g", "i.e", "approx", "fig"}


def _abbreviation(sentence: str) -> bool:
    if not sentence.endswith("."):
        return False
    word = sentence[:-1].rsplit(None, 1)[-1].lower() if sentence[:-1].strip() else ""
    return word in ABBREVIATIONS or (len(word) == 1 and word.isalpha())


def sentences(para: str) -> list[str]:
    """The sentences of one line of text."""
    out: list[str] = []
    for s in SENTENCE_END.split(" ".join(para.split())):
        s = s.strip()
        if not s:
            continue
        if out and _abbreviation(out[-1]):
            out[-1] += " " + s
        else:
            out.append(s)
    return out


def split_text(text: str, first_limit: int = 100, limit: int = 300) -> list[str]:
    """Sentences, with long ones cut at clauses. The first chunk is kept short so audio starts sooner."""
    chunks: list[str] = []
    for para in re.split(r"\n\s*\n|\n", text):
        for sentence in sentences(para):
            chunks.extend(_split_long(sentence, limit))
    if chunks and len(chunks[0]) > first_limit:
        head = _split_long(chunks[0], first_limit)
        chunks = [head[0], " ".join(head[1:])] + chunks[1:] if len(head) > 1 else chunks
        chunks = [c for c in chunks if c]
    # Fold very short fragments ("Hi.", "OK,") into the next chunk; tiny inputs sound odd on some models.
    merged: list[str] = []
    carry = ""
    for c in chunks:
        c = f"{carry} {c}".strip() if carry else c
        if len(c.split()) < 3 and c is not chunks[-1]:
            carry = c
        else:
            merged.append(c)
            carry = ""
    if carry:
        merged.append(carry)
    return merged


def whole_text(text: str) -> list[str]:
    text = text.strip()
    return [text] if text else []


# Streaming mode -> how the input text is cut into the chunks sent to the worker.
CHUNKERS = {"sentence": split_text, "native": whole_text}
assert set(CHUNKERS) == set(STREAMING_MODES)

# [tag], but not Kokoro's pronunciation links like [Kokoro](/kˈOkəɹO/).
TAG = re.compile(r"\[([A-Za-z][A-Za-z ]*)\](?!\()")
RESET_TAG = "normal"


# Free-form style tags (freeFormStyles, e.g. VoxCPM2): any bracketed description, like [warm, teasing, a little smug].
FREE_TAG = re.compile(r"\[([^\[\]()]{1,300})\](?!\()")


class Styles:
    """A model's style tags: the listed ones, or with free_form any bracketed text except its sound tags."""

    def __init__(self, style_tags: list[str] = (), free_form: bool = False, sound_tags: list[str] = ()) -> None:
        self.names = set(style_tags)
        self.free_form = free_form
        self.sounds = set(sound_tags)
        self.pattern = FREE_TAG if free_form else TAG

    @staticmethod
    def name(m: re.Match) -> str:
        return " ".join(m.group(1).split()).lower()

    def is_style(self, name: str) -> bool:
        return name in self.names or (self.free_form and name != RESET_TAG and name not in self.sounds)

    @classmethod
    def of(cls, cfg: ModelConfig) -> "Styles":
        return cls(cfg.style_tags, cfg.free_form_styles, cfg.sound_tags)


class StyleCarry:
    """Repeats the last style tag at the start of later chunks, since each chunk is a separate
    generation. [normal] ends the style and is removed (also for models without style tags)."""

    def __init__(self, styles: Styles | list[str]) -> None:
        self.styles = styles if isinstance(styles, Styles) else Styles(styles)
        self.active: str | None = None

    def apply(self, chunk: str) -> str:
        s = self.styles
        tags = list(s.pattern.finditer(chunk))
        first = tags[0] if tags and not chunk[: tags[0].start()].strip() else None
        opens_with_style = first is not None and (s.is_style(s.name(first)) or s.name(first) == RESET_TAG)
        text = chunk if self.active is None or opens_with_style else f"[{self.active}] {chunk}"
        for m in tags:
            name = s.name(m)
            if s.is_style(name):
                self.active = m.group(1).strip()
            elif name == RESET_TAG:
                self.active = None
        return " ".join(s.pattern.sub(lambda m: "" if s.name(m) == RESET_TAG else m.group(0), text).split())


def split_styles(chunk: str, styles: Styles | list[str]) -> list[str]:
    """Cut a chunk before every style tag or [normal] that isn't at its start, so a style starts and ends where it
    is written: workers apply a chunk's style to the whole chunk (Zonos), or get the whole text as one chunk
    (native streaming, e.g. VoxCPM2)."""
    s = styles if isinstance(styles, Styles) else Styles(styles)
    cuts = [m.start() for m in s.pattern.finditer(chunk)
            if (s.is_style(s.name(m)) or s.name(m) == RESET_TAG) and chunk[:m.start()].strip()]
    pieces = [chunk[a:b].strip() for a, b in zip([0, *cuts], [*cuts, len(chunk)])]
    return [p for p in pieces if p]


def carry_styles(chunks: list[str], styles: Styles | list[str], split: bool = False) -> list[str]:
    s = styles if isinstance(styles, Styles) else Styles(styles)
    carry = StyleCarry(s)
    # Always cut at [normal] (a style can only end at a chunk start); at style tags too with splitAtStyles.
    pieces = [p for chunk in chunks for p in split_styles(chunk, s if split else Styles())]
    return [text for text in map(carry.apply, pieces) if text]


# Where text that arrives in pieces can be cut: after a sentence end and its space, or at a line break.
BOUNDARY = re.compile(r"(?<=[.!?…])[\"'”’)\]]*\s+|\n")


class TextStream:
    """Cuts text that arrives in pieces (LLM tokens) into chunks to synthesize, the way split_text
    cuts whole text. Text is only cut where a sentence has clearly ended (punctuation plus a space,
    or a line break), so a half-received word or number never goes out. The first chunk is short so
    audio starts soon; later ones may hold several sentences that arrived meanwhile, up to a limit
    that grows (100, 150, 225, 300 chars) so generation stays ahead of playback."""

    def __init__(self, styles: Styles | list[str] = (), first_limit: int = 100, limit: int = 300,
                 growth: float = 1.5) -> None:
        self.first_limit, self.max_limit, self.growth = first_limit, limit, growth
        self.styles = styles if isinstance(styles, Styles) else Styles(styles)
        self.raw = ""  # text after the last boundary
        self.ready: list[str] = []  # complete sentences
        self.count = 0  # chunks handed out
        self.forced = False  # flush: speak what is there now, even a short fragment

    @property
    def limit(self) -> int:
        return int(min(self.max_limit, self.first_limit * self.growth ** self.count))

    def push(self, text: str) -> None:
        self.raw += text
        self._cut(final=False)

    def flush(self) -> None:
        self._cut(final=True)
        self.forced = True

    def _cut(self, final: bool) -> None:
        end = len(self.raw) if final else 0
        if not final:
            for m in reversed(list(BOUNDARY.finditer(self.raw))):
                if "\n" in m.group() or not _abbreviation(self.raw[:m.start()].rstrip()):
                    end = m.end()
                    break
        if not end:
            return
        done, self.raw = self.raw[:end], self.raw[end:]
        for para in done.split("\n"):
            self.ready.extend(sentences(para))

    def _starts_style(self, sentence: str) -> bool:
        """Starts with a style tag or [normal]: begin a new chunk there, so a carried style doesn't spill over."""
        m = self.styles.pattern.match(sentence)
        return m is not None and (self.styles.is_style(Styles.name(m)) or Styles.name(m) == RESET_TAG)

    def take(self, final: bool = False) -> str | None:
        """The next chunk, or None if more text is needed first. final = no more text is coming."""
        if final:
            self._cut(final=True)
        force = final or self.forced
        limit = self.limit
        if not self.ready and not force:
            # A long run without a sentence end: cut at a clause (or word), keeping back the last word,
            # which may still be arriving.
            cut = max(self.raw.rfind(" "), self.raw.rfind("\t"))
            safe = " ".join(self.raw[:cut].split()) if cut > 0 else ""
            if len(safe) > limit:
                pieces = _split_long(safe, limit)
                if len(pieces) > 1:
                    self.ready.extend(pieces[:-1])
                    self.raw = pieces[-1] + self.raw[cut:]
        if not self.ready:
            self.forced = False
            return None
        chunk = self.ready.pop(0)
        # Fold very short fragments ("Hi.", "OK.") into the next sentence, as split_text does.
        while len(chunk.split()) < 3 and self.ready:
            chunk += " " + self.ready.pop(0)
        if len(chunk.split()) < 3 and not force:
            self.ready.insert(0, chunk)
            return None
        if len(chunk) > limit:
            pieces = _split_long(chunk, limit)
            chunk = pieces[0]
            rest = " ".join(pieces[1:])
            if rest:
                self.ready.insert(0, rest)
        while self.ready and len(chunk) + 1 + len(self.ready[0]) <= limit and not self._starts_style(self.ready[0]):
            chunk += " " + self.ready.pop(0)
        self.count += 1
        if not self.ready and not self.raw.strip():
            self.forced = False
        return chunk


MEDIA_TYPES = {
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "audio/pcm",
}
# format -> (container, codec, output sample rate or None to keep)
AV_FORMATS = {
    "mp3": ("mp3", "libmp3lame", None),
    "opus": ("ogg", "libopus", 48000),
    "aac": ("adts", "aac", None),
    "flac": ("flac", "flac", None),
}


class Encoder:
    """Turns int16 mono PCM into the requested format, returning bytes as they become available."""

    def __init__(self, fmt: str, rate: int, streaming: bool) -> None:
        self.fmt, self.rate, self.streaming = fmt, rate, streaming
        self.sent = 0
        self.total = 0
        self.header_sent = False
        if fmt in AV_FORMATS:
            container, codec, out_rate = AV_FORMATS[fmt]
            self.buf = io.BytesIO()
            # Flush each packet (and short Ogg pages) so streamed audio leaves right away.
            opts = {"flush_packets": "1"}
            if container == "ogg":
                opts["page_duration"] = "20000"
            self.container = av.open(self.buf, "w", format=container, container_options=opts)
            self.stream = self.container.add_stream(codec, rate=out_rate or rate, layout="mono")
            self.pts = 0

    def _wav_header(self, data_len: int) -> bytes:
        import struct

        return b"RIFF" + struct.pack("<I", min(36 + data_len, 0xFFFFFFFF)) + b"WAVEfmt " + struct.pack(
            "<IHHIIHH", 16, 1, 1, self.rate, self.rate * 2, 2, 16) + b"data" + struct.pack("<I", min(data_len, 0xFFFFFFFF))

    def _drain(self) -> bytes:
        data = self.buf.getvalue()[self.sent:]
        self.sent += len(data)
        return data

    def write(self, pcm: np.ndarray) -> bytes:
        if self.fmt == "pcm":
            return pcm.tobytes()
        if self.fmt == "wav":
            out = pcm.tobytes()
            if self.streaming and not self.header_sent:
                self.header_sent = True
                return self._wav_header(0xFFFFFFFF - 36) + out
            return out
        frame = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = self.rate
        frame.pts = self.pts
        self.pts += pcm.shape[0]
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        return self._drain()

    def close(self) -> bytes:
        if self.fmt in AV_FORMATS:
            for packet in self.stream.encode(None):
                self.container.mux(packet)
            self.container.close()
            return self._drain()
        return b""


def encode_all(fmt: str, rate: int, pcm: bytes) -> bytes:
    samples = np.frombuffer(pcm, dtype="<i2")
    if fmt == "wav":
        enc = Encoder(fmt, rate, streaming=False)
        return enc._wav_header(len(pcm)) + pcm
    enc = Encoder(fmt, rate, streaming=False)
    return enc.write(samples) + enc.close()


# --------------------------------------------------------------------------- #
# HTTP app
# --------------------------------------------------------------------------- #
client: httpx.AsyncClient


# --------------------------------------------------------------------------- #
# Keep-warm: the GPU drops to idle clocks a few seconds after a request, and the next request then
# waits ~100-330 ms for it to clock back up. While a conversation is active (any STT or TTS
# request in the last `duration` seconds, or an STT stream open), a tiny generation on the loaded
# TTS model every `interval` seconds keeps the clocks up.
# --------------------------------------------------------------------------- #
_warm_cfg = RAW_CONFIG.get("keepWarm") or {}
WARM_ENABLED = bool(_warm_cfg.get("enabled", True))
WARM_INTERVAL = float(_warm_cfg.get("interval", 2))
WARM_FOR = float(_warm_cfg.get("duration", 30))
WARM_TEXT = str(_warm_cfg.get("text", "Hi."))
warm_until = 0.0


def note_activity() -> None:
    global warm_until
    warm_until = max(warm_until, time.monotonic() + WARM_FOR)


async def keep_warm() -> None:
    while True:
        await asyncio.sleep(WARM_INTERVAL)
        if not WARM_ENABLED:
            continue
        if any(c.current is not None and c.current.inflight for c in (STT, TTS)):
            note_activity()  # a live STT stream (user talking) or a reply in progress
        w = TTS.current
        if (time.monotonic() > warm_until or w is None or not w.alive() or w.inflight
                or not w.cfg.keep_warm or time.monotonic() - w.last_used < WARM_INTERVAL):
            continue
        try:  # straight to the worker: never loads or swaps a model, and isn't counted as activity
            await client.post(w.base + "/synthesize", timeout=10,
                              json={"chunks": [WARM_TEXT], "voice": None, "speed": 1.0, "options": {}})
        except Exception:
            pass  # e.g. the worker was swapped out meanwhile


async def idle_reaper() -> None:
    while True:
        await asyncio.sleep(10)
        for cat in ALL_CATEGORIES:
            w = cat.current
            if w and w.ttl > 0 and w.inflight == 0 and time.monotonic() - w.last_used > w.ttl:
                log(f"{w.name} idle for {w.ttl:.0f}s, unloading")
                await cat.unload()


async def preload() -> None:
    for name in RAW_CONFIG.get("preload") or []:
        for cat in ALL_CATEGORIES:
            if name in cat.models:
                try:
                    async with cat.use(name, client):
                        pass
                except Exception as e:
                    log(f"preload of {name} failed: {e}")


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI):
    global client
    client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10))
    tasks = [asyncio.create_task(idle_reaper()), asyncio.create_task(preload()), asyncio.create_task(keep_warm()),
             asyncio.create_task(monitor())]
    try:
        yield
    finally:
        for t in tasks:
            t.cancel()
        for cat in ALL_CATEGORIES:
            await cat.unload()
        await client.aclose()


app = FastAPI(title="Audio gateway", lifespan=lifespan)


def bearer(header: str | None) -> str | None:
    if header and header.lower().startswith("bearer "):
        return header[7:].strip()
    return None


def check_key(token: str | None) -> bool:
    return API_KEY is None or token == API_KEY


def require_key(request: Request) -> None:
    if not check_key(bearer(request.headers.get("authorization"))):
        raise HTTPException(401, "Invalid or missing API key", headers={"WWW-Authenticate": "Bearer"})


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "auth": API_KEY is not None,
        "stt": STT.current.name if STT.current else None,
        "tts": TTS.current.name if TTS.current else None,
        "loaded": {"stt": STT.loaded(), "tts": TTS.loaded()},  # every slot's model
    }


@app.get("/running")
def running(request: Request) -> dict:
    require_key(request)
    now = time.monotonic()
    return {
        "keep_warm": {"enabled": WARM_ENABLED, "active": now < warm_until,
                      "remaining_s": round(max(0.0, warm_until - now), 1)},
    } | {
        cat.name: None if cat.current is None else {
            "model": cat.current.name,
            "port": cat.current.port,
            "alive": cat.current.alive(),
            "inflight": cat.current.inflight,
            "idle_s": round(now - cat.current.last_used, 1),
            "uptime_s": round(now - cat.current.started_at, 1) if cat.current.started_at else 0,
        }
        for cat in ALL_CATEGORIES
    }


@app.post("/unload")
async def unload(request: Request, category: str | None = None) -> dict:
    require_key(request)
    for cat in ALL_CATEGORIES:  # "stt" also unloads the stt slots ("stt:<slot>"); "stt:<slot>" just that one
        if category is None or cat.name == category or cat.name.split(":")[0] == category:
            await cat.unload()
    return health()


# ---- Web UI and its admin API ---------------------------------------------- #
UI_PATH = HERE / "ui.html"


@app.get("/", include_in_schema=False)
def root() -> Response:
    return Response(status_code=307, headers={"Location": "/ui"})


@app.get("/ui", include_in_schema=False)
def ui() -> Response:
    """The status page. It holds no data itself: it asks for the API key and calls /admin/*."""
    return Response(UI_PATH.read_text(encoding="utf-8"), media_type="text/html")


def model_status(cat: Category, m: ModelConfig, gpu: dict[str, Any]) -> dict[str, Any]:
    now = time.monotonic()
    worker_name = cat.worker_name(m.name)
    w = cat.current if cat.current is not None and cat.current.name == worker_name else None
    s = stats(m.name)
    item: dict[str, Any] = {
        "name": m.name, "category": m.category, "slot": cat.name, "base": m.base, "post": m.post,
        "aliases": m.aliases, "description": m.description, "default_ttl": m.ttl,
        "default": m.name == (CATEGORIES[m.category].default if m.category in CATEGORIES else m.name),
        "state": "unloaded", "load_error": cat.load_error.get(worker_name),
        "stats": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items() if k not in ("first_sum", "first_n")}
                 | {"first_ms": round(s["first_sum"] / s["first_n"] * 1000) if s["first_n"] else None,
                    "rtf": round(s["busy_s"] / s["audio_s"], 3) if s["audio_s"] else None},
    }
    if cat.loading == worker_name:
        item["state"] = "loading"
    if w is not None:
        pids = process_tree(w.proc.pid) if w.alive() else []
        vram = sum(gpu.get("per_pid", {}).get(p, 0) for p in pids) if gpu.get("per_pid") else None
        item.update({
            "state": "error" if w.error else "busy" if w.inflight else "loaded",
            "shared_with": worker_name if worker_name != m.name else None,
            "error": w.error, "pid": w.proc.pid if w.proc else None, "port": w.port, "inflight": w.inflight,
            "uptime_s": round(now - w.started_at) if w.started_at else 0, "idle_s": round(now - w.last_used),
            "ttl": w.ttl, "unload_in_s": max(0, round(w.ttl - (now - w.last_used))) if w.ttl > 0 else None,
            "load_s": round(w.load_s, 1), "vram": vram, "ram": ram_of(pids),
        })
    return item


@app.get("/admin/status")
async def admin_status(request: Request) -> dict:
    require_key(request)
    gpu = await GPU.read()
    groups = []
    for group in CATEGORIES.values():
        for slot in group.slots.values():
            groups.append({"slot": slot.name, "category": group.name,
                           "models": [model_status(slot, m, gpu) for m in slot.models.values()]})
    for cat in POST.values():
        groups.append({"slot": cat.name, "category": "post", "models": [model_status(cat, m, gpu) for m in cat.models.values()]})
    mine = [p for c in ALL_CATEGORIES if c.current is not None and c.current.alive() for p in process_tree(c.current.proc.pid)]
    system: dict[str, Any] = {"gpu": {k: v for k, v in gpu.items() if k != "per_pid"}}
    system["gpu"]["gateway"] = (sum(gpu.get("per_pid", {}).get(p, 0) for p in mine)
                                + (SWAP.vram if SWAP is not None else 0)) if gpu.get("per_pid") else None
    if psutil is not None:
        vm = psutil.virtual_memory()
        system["ram"] = {"total": vm.total, "used": vm.total - vm.available, "gateway": ram_of([os.getpid(), *mine])}
        system["cpu"] = psutil.cpu_percent(interval=None)
    return {"system": system, "slots": groups, "recent": list(RECENT)[:40], "config_ttl": RAW_CONFIG.get("ttl", 0),
            "scheduler": await scheduler_status(gpu)}


async def scheduler_status(gpu: dict[str, Any]) -> dict[str, Any]:
    now = time.monotonic()
    units, _ = await measure_units(fresh=False)
    used = gpu.get("used") or 0
    ours = sum(u.vram for u in units)
    sets = []
    for s in sorted(SCHED.sets.values(), key=lambda s: -s.priority):
        members = []
        for i, alts in enumerate(s.members):
            loaded = next((a for a in alts if "*" not in a and model_loaded(a)), None)
            if loaded is None:
                loaded = next((u.name for u in units if any(scheduler.fnmatch.fnmatchcase(u.name, a) for a in alts)), None)
            members.append({"alternatives": alts, "optional": i in s.optional, "loaded": loaded})
        sets.append({"name": s.name, "priority": s.priority, "state": SCHED.set_state(s, now), "pinned": s.name in SCHED.pinned,
                     "on_full": s.on_full, "live": s.live, "warm": s.warm, "description": s.description, "members": members})
    swap = None
    if SWAP is not None:
        fp = SCHED.footprint(SWAP.current) if SWAP.current else None
        swap = {"model": SWAP.current, "state": SWAP.state, "vram": SWAP.vram, "ram": SWAP.ram, "inflight": SWAP.busy(),
                "idle_s": round(now - SCHED.last_used[SWAP.current]) if SWAP.current in SCHED.last_used else None,
                "footprint": None if fp is None else {"vram": fp[0], "source": fp[2]},
                "sets": [s.name for s in SCHED.sets_of(SWAP.current)] if SWAP.current else [],
                "models": sorted(SWAP.models)}
    return {
        "budget": {"ceiling": SCHED.vram_ceiling, "used": used, "ours": ours, "others": max(0, used - ours),
                   "free": SCHED.vram_ceiling - used, "ram_reserve": SCHED.ram_reserve,
                   "units": [{"name": u.name, "slot": u.slot, "vram": u.vram, "ram": u.ram, "inflight": u.inflight,
                              "rank": SCHED.rank(u.name, now)[0], "protected": SCHED.rank(u.name, now)[1]} for u in units]},
        "sets": sets, "llama_swap": swap, "decisions": list(SCHED.decisions)[:60],
        "loading": LOAD_LOCK.locked(),
    }


class AdminModel(BaseModel):
    model: str
    ttl: float | None = None  # idle seconds before unloading; 0 = never; None = the model's configured ttl


def admin_category(model: str) -> tuple[Category, str]:
    for group in CATEGORIES.values():
        name = group.lookup.get(model.lower())
        if name is not None:
            return group.slot_of[name], name
    if model in POST:
        return POST[model], model
    raise HTTPException(404, f"unknown model '{model}'")


@app.post("/admin/load")
async def admin_load(body: AdminModel, request: Request) -> dict:
    """Start loading a model (in the background; the status shows "loading") and optionally set its idle timer.
    It goes through the scheduler like any request: it may evict others, or be refused (shown in the decision log)."""
    require_key(request)
    if SWAP is not None and SWAP.knows(body.model):
        async def load_swap() -> None:
            with contextlib.suppress(HTTPException):
                await admit_swap(body.model)
        asyncio.create_task(load_swap())
        return {"loading": body.model}
    cat, name = admin_category(body.model)

    async def load() -> None:
        try:
            await admit_model(cat, name, fallbacks=False)
            if body.ttl is not None and cat.current is not None:
                cat.current.ttl = max(0.0, body.ttl)
        except Exception as e:
            log(f"loading {name} from the web UI failed: {getattr(e, 'detail', e)}")

    asyncio.create_task(load())
    await asyncio.sleep(0.05)
    return {"loading": cat.worker_name(name)}


@app.post("/admin/unload")
async def admin_unload(body: AdminModel, request: Request) -> dict:
    require_key(request)
    if SWAP is not None and SWAP.current == body.model:
        async with LOAD_LOCK:
            await SWAP.unload()
        SCHED.log("unloaded", body.model, "from the web UI")
        return {"unloaded": body.model}
    cat, name = admin_category(body.model)
    if cat.is_loaded(name):
        await cat.unload()
        SCHED.log("unloaded", cat.worker_name(name), "from the web UI")
    return {"unloaded": cat.worker_name(name)}


class AdminSet(BaseModel):
    name: str
    active: bool


@app.post("/admin/sets")
async def admin_sets(body: AdminSet, request: Request) -> dict:
    """Pin a set (it counts as in use, so lower priorities can't evict it, and its members load now, evicting what
    they may) or release it (unpinned; its members unload unless another set in use needs them)."""
    require_key(request)
    s = SCHED.sets.get(body.name)
    if s is None:
        raise HTTPException(404, f"unknown set '{body.name}'")
    SCHED.set_pinned(s.name, body.active)
    if body.active:
        SCHED.log("pinned", s.name, "from the web UI")
        asyncio.create_task(warm_set(s.name, [alts for i, alts in enumerate(s.members) if i not in s.optional],
                                     only_idle=False))
    else:
        SCHED.log("released", s.name, "from the web UI")
        now = time.monotonic()
        units, _ = await measure_units(fresh=False)
        for u in units:
            needed = any(o is not s and SCHED.set_state(o, now) != "idle" for o in SCHED.sets_of(u.name))
            if s.contains(u.name) and not u.inflight and not needed:
                async with LOAD_LOCK:
                    await evict([u], f"{s.name} released")
    return {"set": s.name, "pinned": body.active}


@app.post("/admin/ttl")
async def admin_ttl(body: AdminModel, request: Request) -> dict:
    """Change the idle timer of a loaded model (until it unloads; the next load uses the configured ttl)."""
    require_key(request)
    cat, name = admin_category(body.model)
    if not cat.is_loaded(name) or cat.current is None:
        raise HTTPException(409, f"{name} is not loaded")
    cat.current.ttl = cat.current.cfg.ttl if body.ttl is None else max(0.0, body.ttl)
    cat.current.last_used = time.monotonic()  # the new timer counts from now
    return {"model": cat.current.name, "ttl": cat.current.ttl}


def model_entry(cat: Category, m: ModelConfig) -> dict:
    item = {
        "id": m.name,
        "object": "model",
        "owned_by": "local",
        "aliases": m.aliases,
        "description": m.description,
        "default": m.name == cat.default,
        "loaded": cat.is_loaded(m.name),
        "features": m.features,
        "has_guide": m.guide is not None and m.guide.is_file(),
        # models in one slot swap; other slots stay loaded alongside
        "slot": cat.slot_of[m.name].name if isinstance(cat, Group) else cat.name,
    }
    if cat.name == "tts":
        item["streaming"] = m.streaming
        item["tags"] = {"style": m.style_tags, "sound": m.sound_tags, "reset": RESET_TAG if m.style_tags else None}
        item["base"] = m.base  # shares this model's worker: switching between them doesn't reload
        item["post"] = m.post  # post processor the audio goes through, e.g. "lavasr"
    return item


def model_list(cat: Category) -> dict:
    return {"object": "list", "data": [model_entry(cat, m) for m in cat.models.values()]}


def model_detail(cat: Category, model_id: str) -> dict:
    """One model, plus its guide: Markdown on what it supports and how to use it well."""
    name = cat.lookup.get(model_id.lower())
    if name is None:
        raise HTTPException(404, f"unknown {cat.name.upper()} model '{model_id}'; see /{cat.name}/v1/models")
    m = cat.models[name]
    item = model_entry(cat, m)
    item["guide"] = m.guide.read_text(encoding="utf-8") if item["has_guide"] else None
    return item


@app.get("/stt/v1/models")
def stt_models(request: Request) -> dict:
    require_key(request)
    return model_list(STT)


@app.get("/stt/v1/models/{model_id}")
def stt_model(model_id: str, request: Request) -> dict:
    require_key(request)
    return model_detail(STT, model_id)


@app.get("/tts/v1/models")
def tts_models(request: Request) -> dict:
    require_key(request)
    return model_list(TTS)


@app.get("/tts/v1/models/{model_id}")
def tts_model(model_id: str, request: Request) -> dict:
    require_key(request)
    return model_detail(TTS, model_id)


# ---- STT ------------------------------------------------------------------ #
@app.post("/stt/v1/audio/transcriptions")
async def transcriptions(request: Request) -> Response:
    require_key(request)
    body = await request.body()
    form = await request.form()
    requested = form.get("model")
    await form.close()
    t0 = time.monotonic()
    size = f"{len(body) / 1024:.0f} KB upload"
    async with STT.use(requested if isinstance(requested, str) else None, client) as w:
        ready = time.monotonic()
        try:
            r = await client.post(
                w.base + "/v1/audio/transcriptions",
                content=body,
                headers={"content-type": request.headers.get("content-type", "")},
            )
        except httpx.HTTPError as e:
            detail = f"{type(e).__name__}: {e}"
            await note_failure(w, detail)
            record(w.name, "transcribe", False, t0, ready, size=size, error=detail)
            raise HTTPException(502, f"{w.name} failed: {detail}") from e
        if r.status_code >= 500:
            await note_failure(w, r.text)
    audio = None
    with contextlib.suppress(Exception):
        audio = float(r.json()["duration"])  # verbose_json only
    record(w.name, "transcribe", r.status_code < 400, t0, ready, audio_s=audio, size=size,
           error=None if r.status_code < 400 else r.text)
    return Response(r.content, status_code=r.status_code, media_type=r.headers.get("content-type"),
                    headers={"X-Model": w.name})


@app.websocket("/stt/v1/stream")
async def stt_stream(ws: WebSocket) -> None:
    token = ws.query_params.get("token") or bearer(ws.headers.get("authorization"))
    if not check_key(token):
        await ws.close(code=4401, reason="Invalid or missing API key")
        return
    params = {k: v for k, v in ws.query_params.items() if k not in ("token", "model")}
    sent = 0  # audio bytes passed on, for the stats
    try:
        async with STT.use(ws.query_params.get("model"), client) as w:
            t0 = time.monotonic()
            url = f"ws://127.0.0.1:{w.port}/v1/stream" + (f"?{urlencode(params)}" if params else "")
            async with contextlib.AsyncExitStack() as done:
                SCHED.stream_opened(w.name)  # a live conversation: its set's models are protected while it lasts
                done.callback(SCHED.stream_closed, w.name)
                done.callback(lambda: record(w.name, "live stream", True, t0,
                                             audio_s=sent / 2 / float(params.get("rate") or 16000)))
                upstream = await done.enter_async_context(websockets.connect(url, max_size=None))
                await ws.accept()

                async def client_to_worker() -> None:
                    nonlocal sent
                    while True:
                        msg = await ws.receive()
                        if msg["type"] == "websocket.disconnect":
                            return
                        if msg.get("bytes") is not None:
                            sent += len(msg["bytes"])
                            await upstream.send(msg["bytes"])
                        elif msg.get("text") is not None:
                            await upstream.send(msg["text"])

                async def worker_to_client() -> None:
                    async for msg in upstream:
                        if isinstance(msg, bytes):
                            await ws.send_bytes(msg)
                        else:
                            await ws.send_text(msg)

                tasks = [asyncio.create_task(client_to_worker()), asyncio.create_task(worker_to_client())]
                _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for t in pending:
                    t.cancel()
                with contextlib.suppress(Exception):
                    await ws.close()
    except HTTPException as e:
        await ws.close(code=1011, reason=str(e.detail)[:120])
    except Exception as e:  # upstream refused or dropped
        log(f"stream error: {e}")
        with contextlib.suppress(Exception):
            await ws.close(code=1011, reason="upstream error")


# ---- TTS ------------------------------------------------------------------ #
class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    input: str
    model: str | None = None
    voice: str | None = None
    response_format: str = "mp3"
    speed: float = 1.0
    stream: bool = False
    instructions: str | None = None  # voice/style description (OpenAI field); used by models that support it


@app.get("/tts/v1/audio/voices")
async def voices(request: Request, model: str | None = None) -> Response:
    """Voices of a model, from config.yaml, so asking does not load the model.
    No model = the loaded model (else the default). An unknown model name is a 404."""
    require_key(request)
    if model:
        name = TTS.lookup.get(model.lower())
        if name is None:
            raise HTTPException(404, f"unknown TTS model '{model}'; see /tts/v1/models")
    else:
        name = TTS.resolve(None)
    cfg = TTS.models[name]
    if cfg.voices is None and cfg.voices_dir is None:
        async with TTS.use(name, client) as w:  # no static list: ask the worker (loads it)
            r = await client.get(w.base + "/voices")
        return Response(r.content, status_code=r.status_code, media_type="application/json", headers={"X-Model": name})
    names = list(cfg.voices or [])
    if cfg.voices_dir is not None and cfg.voices_dir.is_dir():
        names += [p.stem for p in sorted(cfg.voices_dir.glob("*.wav")) if p.stem not in names]
    default = cfg.default_voice if cfg.default_voice in names else (names[0] if names else None)
    return JSONResponse({"voices": names, "default": default}, headers={"X-Model": name})


async def post_process(name: str, source, rate: int, stack: contextlib.AsyncExitStack):
    """Run streamed int16 PCM through post processor `name` (a worker with WS /process).
    Returns the processed stream and its sample rate. The worker stays loaded next to the TTS model."""
    if not POST[name].is_loaded(name):
        await admit_model(POST[name], name, fallbacks=False)
    worker = await stack.enter_async_context(POST[name].use(name, client))
    ws = await stack.enter_async_context(
        websockets.connect(f"ws://127.0.0.1:{worker.port}/process?rate={rate}", max_size=None))
    ready = json.loads(await ws.recv())

    async def feed() -> None:
        rest = b""
        async for piece in source:
            piece = rest + piece
            cut = len(piece) // 2 * 2  # whole samples only
            rest = piece[cut:]
            if cut:
                await ws.send(piece[:cut])
        await ws.send("end")

    async def processed():
        sender = asyncio.create_task(feed())
        try:
            async for msg in ws:
                if isinstance(msg, bytes):
                    yield msg
                elif json.loads(msg).get("type") == "done":
                    break
            await sender  # surface errors from the TTS side
        finally:
            if not sender.done():
                sender.cancel()

    return processed(), int(ready["sample_rate"])


@app.post("/tts/v1/audio/speech")
async def speech(req: SpeechRequest, request: Request) -> Response:
    require_key(request)
    fmt = req.response_format.lower()
    if fmt not in MEDIA_TYPES:
        raise HTTPException(400, f"response_format must be one of {', '.join(MEDIA_TYPES)}")
    if not req.input.strip():
        raise HTTPException(400, "input is empty")

    t0 = time.monotonic()
    name = TTS.resolve(req.model)
    cfg = TTS.models[name]  # the requested model or variant; its worker may be the base's
    chunks = carry_styles(CHUNKERS[cfg.streaming](req.input), Styles.of(cfg), cfg.split_at_styles)
    if not chunks:  # e.g. the input was only "[normal]"
        raise HTTPException(400, "input is empty")
    payload = {"chunks": chunks, "voice": req.voice, "speed": req.speed, "instructions": req.instructions,
               "options": req.model_extra or {}}

    stack = contextlib.AsyncExitStack()
    w: Worker | None = None
    size = f"{len(req.input)} chars"
    try:
        w = await stack.enter_async_context(TTS.use(name, client))
        upstream = await client.send(client.build_request("POST", w.base + "/synthesize", json=payload), stream=True)
        stack.push_async_callback(upstream.aclose)
        if upstream.status_code != 200:
            detail = (await upstream.aread()).decode("utf-8", "replace")
            if upstream.status_code >= 500:
                await note_failure(w, detail)
            raise HTTPException(upstream.status_code, detail)
        rate = int(upstream.headers.get("x-sample-rate", "24000"))
        source = upstream.aiter_bytes()
        if cfg.post:
            source, rate = await post_process(cfg.post, source, rate, stack)
    except BaseException as e:
        await stack.aclose()
        if isinstance(e, Exception):
            if w is not None and isinstance(e, httpx.HTTPError):
                await note_failure(w, f"{type(e).__name__}: {e}")
            record(name, "speech", False, t0, size=size,
                   error=str(e.detail) if isinstance(e, HTTPException) else f"{type(e).__name__}: {e}")
        raise
    ready = time.monotonic()  # model(s) loaded, generation running
    first_at: float | None = None

    async def timed(src):
        nonlocal first_at
        async for piece in src:
            if first_at is None:
                first_at = time.monotonic()
            yield piece

    source = timed(source)
    headers = {"X-Model": name, "X-Sample-Rate": str(rate if fmt != "opus" else 48000)}
    log(f"speech {name} {fmt}{' stream' if req.stream else ''} {len(req.input)} chars: started after "
        f"{time.monotonic() - t0:.1f}s")

    if not req.stream:
        try:
            pcm = b"".join([piece async for piece in source])
        except Exception as e:
            if isinstance(e, httpx.HTTPError):
                await note_failure(w, f"{type(e).__name__}: {e}")
            record(name, "speech", False, t0, ready, size=size, error=f"{type(e).__name__}: {e}")
            raise
        finally:
            await stack.aclose()
        data = await asyncio.to_thread(encode_all, fmt, rate, pcm[: len(pcm) // 2 * 2])
        log(f"speech {name}: done in {time.monotonic() - t0:.1f}s, {len(pcm) / 2 / rate:.1f}s audio")
        record(name, "speech", True, t0, ready, audio_s=len(pcm) / 2 / rate, first_at=first_at, size=size)
        return Response(data, media_type=MEDIA_TYPES[fmt], headers=headers)

    async def body():
        enc = Encoder(fmt, rate, streaming=True)
        rest = b""
        samples = 0
        outcome = "client went away"
        try:
            async for piece in source:
                piece = rest + piece
                cut = len(piece) // 2 * 2
                rest = piece[cut:]
                if cut:
                    samples += cut // 2
                    out = enc.write(np.frombuffer(piece[:cut], dtype="<i2"))
                    if out:
                        yield out
            tail = enc.close()
            if tail:
                yield tail
            outcome = "done"
        except Exception as e:
            outcome = f"failed: {e!r}"
            if isinstance(e, httpx.HTTPError):
                await note_failure(w, f"{type(e).__name__}: {e}")
            raise
        finally:
            await stack.aclose()
            log(f"speech {name}: {outcome} after {time.monotonic() - t0:.1f}s, {samples / rate:.1f}s audio")
            record(name, "speech stream", not outcome.startswith("failed"), t0, ready,
                   audio_s=samples / rate, first_at=first_at, size=size,
                   error=outcome if outcome.startswith("failed") else None)

    return StreamingResponse(body(), media_type=MEDIA_TYPES[fmt], headers=headers)


# ---- TTS input streaming --------------------------------------------------- #
# WS /tts/v1/stream: the client sends text as it arrives (e.g. LLM tokens) and gets audio back while
# it is still sending. The gateway decides where to cut the text for each model. One connection can
# carry many turns (replies); each turn is a separate audio stream. Messages are described in README.md.
SETTINGS = ("model", "voice", "speed", "response_format", "instructions")


class Turn:
    def __init__(self, n: int, settings: dict) -> None:
        self.n = n
        self.settings = {**settings, "options": dict(settings["options"])}
        self.model: str | None = None
        with contextlib.suppress(HTTPException):  # no TTS models: run_turn reports it
            self.model = TTS.resolve(settings["model"])
        self.text = TextStream(Styles.of(TTS.models[self.model]) if self.model else Styles())
        self.wake = asyncio.Event()
        self.ended = False  # the client sent "end": no more text for this turn
        self.finished = False  # "done" was sent
        self.task: asyncio.Task | None = None


def apply_settings(settings: dict, data: dict) -> str | None:
    """Update settings from a config message or query parameters. Returns an error, if any."""
    new = {**settings, "options": dict(settings["options"])}
    for key, value in data.items():
        if key in ("type", "token"):
            continue
        if key == "speed":
            try:
                new["speed"] = float(value)
            except (TypeError, ValueError):
                return "speed must be a number"
        elif key == "response_format":
            if str(value).lower() not in MEDIA_TYPES:
                return f"response_format must be one of {', '.join(MEDIA_TYPES)}"
            new["response_format"] = str(value).lower()
        elif key in SETTINGS:
            new[key] = None if value in (None, "") else str(value)
        elif key == "options" and isinstance(value, dict):
            new["options"].update(value)
        else:
            new["options"][key] = value  # model options such as temperature, like extra fields on /speech
    settings.clear()
    settings.update(new)
    return None


async def run_turn(ws: WebSocket, turn: Turn, prev: asyncio.Task | None) -> None:
    if prev is not None:
        await asyncio.wait([prev])  # turns play one after another
    s = turn.settings
    fmt = s["response_format"]
    t0 = time.monotonic()
    w: Worker | None = None
    name = turn.model
    samples, rate, first_at, chars = 0, 24000, None, 0
    ready: float | None = None  # model loaded and the first chunk's text in: generation starts
    try:
        name = turn.model or TTS.resolve(s["model"])
        cfg = TTS.models[name]
        styles = StyleCarry(Styles.of(cfg))
        pieces: list[str] = []  # a chunk cut at style tags (splitAtStyles), not yet sent

        async def next_chunk() -> str | None:
            while True:
                if pieces:
                    chunk = styles.apply(pieces.pop(0))
                    if chunk:  # else it was only a tag like [normal]
                        return chunk
                    continue
                turn.wake.clear()
                chunk = turn.text.take(final=turn.ended)
                if chunk is not None:
                    pieces.extend(split_styles(chunk, Styles.of(cfg) if cfg.split_at_styles else Styles()))
                    continue
                if turn.ended:
                    return None
                await turn.wake.wait()

        chunk = await next_chunk()
        if chunk is None:  # the turn had no speakable text
            await ws.send_json({"type": "done", "turn": turn.n})
            turn.finished = True
            return
        payload = {"voice": s["voice"], "speed": s["speed"], "instructions": s["instructions"], "options": s["options"]}
        async with contextlib.AsyncExitStack() as stack:
            w = await stack.enter_async_context(TTS.use(name, client))

            spoken = ""  # the previous chunk's text, so a worker can put the right pause before the next one

            async def synth(text: str) -> httpx.Response:
                nonlocal spoken, chars
                options = {**payload["options"], "after": spoken[-200:]} if spoken else payload["options"]
                r = await client.send(client.build_request(
                    "POST", w.base + "/synthesize", json={**payload, "options": options, "chunks": [text]}), stream=True)
                spoken = text
                chars += len(text)
                if r.status_code != 200:
                    detail = (await r.aread()).decode("utf-8", "replace")
                    await r.aclose()
                    if r.status_code >= 500:
                        await note_failure(w, detail)
                    raise WorkerError(f"{name} failed ({r.status_code}): {detail[:300]}")
                return r

            ready = time.monotonic()
            first = await synth(chunk)
            stack.push_async_callback(first.aclose)
            rate = int(first.headers.get("x-sample-rate", "24000"))

            async def source():
                r: httpx.Response | None = first
                while r is not None:
                    try:
                        async for piece in r.aiter_bytes():
                            yield piece
                    finally:
                        await r.aclose()
                    text = await next_chunk()  # waits for more text if the client is still sending
                    r = await synth(text) if text else None

            src = source()
            if cfg.post:
                src, rate = await post_process(cfg.post, src, rate, stack)
            await ws.send_json({"type": "start", "turn": turn.n, "model": name, "format": fmt,
                                "sample_rate": 48000 if fmt == "opus" else rate})
            log(f"stream turn {turn.n} {name} {fmt}: audio started after {time.monotonic() - t0:.1f}s")
            enc = Encoder(fmt, rate, streaming=True)
            rest = b""
            async with contextlib.aclosing(src):
                async for piece in src:
                    piece = rest + piece
                    cut = len(piece) // 2 * 2
                    rest = piece[cut:]
                    if cut:
                        if first_at is None:
                            first_at = time.monotonic()
                        samples += cut // 2
                        out = enc.write(np.frombuffer(piece[:cut], dtype="<i2"))
                        if out:
                            await ws.send_bytes(out)
            tail = enc.close()
            if tail:
                await ws.send_bytes(tail)
        await ws.send_json({"type": "done", "turn": turn.n})
        log(f"stream turn {turn.n} {name}: done after {time.monotonic() - t0:.1f}s")
        record(name, "ws turn", True, t0, ready, audio_s=samples / rate, first_at=first_at, size=f"{chars} chars")
    except asyncio.CancelledError:
        log(f"stream turn {turn.n}: cancelled after {time.monotonic() - t0:.1f}s")
        raise
    except Exception as e:
        message = str(e.detail) if isinstance(e, HTTPException) else str(e) or type(e).__name__
        log(f"tts stream turn {turn.n}: {message}")
        if w is not None and isinstance(e, httpx.HTTPError):
            await note_failure(w, f"{type(e).__name__}: {e}")
        if name:
            record(name, "ws turn", False, t0, ready, audio_s=samples / rate, size=f"{chars} chars",
                   error=message)
        with contextlib.suppress(Exception):
            await ws.send_json({"type": "error", "turn": turn.n, "message": message})
            await ws.send_json({"type": "done", "turn": turn.n, "error": True})
    turn.finished = True


@app.websocket("/tts/v1/stream")
async def tts_stream(ws: WebSocket) -> None:
    token = ws.query_params.get("token") or bearer(ws.headers.get("authorization"))
    if not check_key(token):
        await ws.close(code=4401, reason="Invalid or missing API key")
        return
    settings: dict = {"model": None, "voice": None, "speed": 1.0, "response_format": "mp3",
                      "instructions": None, "options": {}}
    await ws.accept()
    error = apply_settings(settings, dict(ws.query_params))
    if error:
        await ws.send_json({"type": "error", "message": error})
    await ws.send_json({"type": "ready"})

    turns: list[Turn] = []  # started and not yet finished, in order
    current: Turn | None = None  # the turn that receives text
    count = 0
    live_model = None
    with contextlib.suppress(HTTPException):
        live_model = TTS.resolve(settings["model"])
    if live_model:
        SCHED.stream_opened(live_model)  # an open speech stream counts as a live conversation

    async def cancel_all() -> None:
        pending = [t for t in turns if t.task and not t.task.done()]
        for t in pending:
            t.task.cancel()
        if pending:
            await asyncio.wait([t.task for t in pending])
        for t in pending:
            if not t.finished:
                t.finished = True
                with contextlib.suppress(Exception):
                    await ws.send_json({"type": "done", "turn": t.n, "cancelled": True})
        turns.clear()

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            turns[:] = [t for t in turns if not t.finished]
            try:
                data = json.loads(msg.get("text") or "")
                if not isinstance(data, dict):
                    raise ValueError
            except ValueError:
                await ws.send_json({"type": "error", "message": 'send JSON text messages, e.g. {"type":"text","text":"Hello"}'})
                continue
            kind = data.get("type")
            if kind == "config":
                error = apply_settings(settings, data)
                await ws.send_json({"type": "error", "message": error} if error else
                                   {"type": "config", **{k: settings[k] for k in SETTINGS}, "options": settings["options"]})
            elif kind == "text":
                if current is None:
                    count += 1
                    current = Turn(count, settings)
                    prev = turns[-1].task if turns else None
                    current.task = asyncio.create_task(run_turn(ws, current, prev))
                    turns.append(current)
                    log(f"stream turn {count} {current.model}: text arriving"
                        + (f" (loading {current.model} first)" if current.model and not TTS.is_loaded(current.model) else ""))
                current.text.push(str(data.get("text") or ""))
                if data.get("flush"):
                    current.text.flush()
                if data.get("end"):
                    current.ended = True
                current.wake.set()
                if current.ended:
                    current = None
            elif kind in ("flush", "end"):
                if current is not None:
                    if kind == "flush":
                        current.text.flush()
                    else:
                        current.ended = True
                    current.wake.set()
                    if current.ended:
                        current = None
            elif kind == "cancel":
                current = None
                await cancel_all()
            else:
                await ws.send_json({"type": "error", "message": f"unknown message type {kind!r}; "
                                    "use text, flush, end, cancel or config"})
    except WebSocketDisconnect:
        pass
    except Exception as e:
        log(f"tts stream error: {e!r}")
    finally:
        if live_model:
            SCHED.stream_closed(live_model)
        open_turns = [t for t in turns if t.task and not t.task.done()]
        log(f"stream closed by the client after {count} turn(s)"
            + (f", {len(open_turns)} unfinished" if open_turns else ""))
        for t in open_turns:
            t.task.cancel()


# --------------------------------------------------------------------------- #
# Fronts: other ports the gateway answers on, in place of the servers it manages, so clients keep their URLs.
#   llm    (1234) llama-swap's port: requests for the gateway's own LLM workers go to them; the rest go to llama-swap
#          (moved to an internal port), after the scheduler made room for the requested model or refused it.
#   embed  (8100) sv-embed's port: the embedding server runs as a gateway worker (GPU, or CPU when there's no room).
# --------------------------------------------------------------------------- #
FRONTS_CFG = RAW_CONFIG.get("fronts") or {}
HOP_HEADERS = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
               "transfer-encoding", "upgrade", "host", "content-length"}
FALLBACK_RETRY: dict[str, float] = {}  # model -> when to try it again after running on its fallback


def front_error(status: int, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "gateway", "code": status}}, status_code=status,
                        headers=headers)


def key_ok(request: Request, keys: list[str]) -> bool:
    if not keys:
        return True
    token = bearer(request.headers.get("authorization")) or request.headers.get("x-api-key")
    return token in keys


def keys_from_env_file(path: Path, var: str) -> list[str]:
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(var + "="):
                value = line.split("=", 1)[1].strip().strip('"')
                return [value] if value else []
    except OSError:
        pass
    return []


async def forward(base: str, path: str, request: Request, body: bytes, stack: contextlib.AsyncExitStack) -> Response:
    """Stream a request to `base` and its answer back. `stack` (e.g. the worker being held) closes when the answer ends."""
    url = base + path + (f"?{request.url.query}" if request.url.query else "")
    headers = [(k, v) for k, v in request.headers.items() if k.lower() not in HOP_HEADERS]
    try:
        up = await client.send(client.build_request(request.method, url, headers=headers, content=body), stream=True)
    except httpx.HTTPError as e:
        await stack.aclose()
        return front_error(502, f"upstream unreachable: {type(e).__name__}: {e}")
    stack.push_async_callback(up.aclose)
    out_headers = {k: v for k, v in up.headers.items() if k.lower() not in HOP_HEADERS}

    async def stream():
        try:
            async for chunk in up.aiter_raw():
                yield chunk
        finally:
            await stack.aclose()

    return StreamingResponse(stream(), status_code=up.status_code, headers=out_headers)


def upstream_path(path: str) -> str:
    """/upstream/<model>/rest -> /rest (llama-swap's direct route, for the gateway's own LLM workers)."""
    if not path.startswith("/upstream/"):
        return path
    parts = path.split("/", 3)
    return "/" + parts[3] if len(parts) > 3 else "/"


async def llm_models(request: Request) -> Response:
    data: dict[str, Any] = {"object": "list", "data": []}
    if SWAP is not None:
        with contextlib.suppress(Exception):
            r = await client.get(SWAP.url + "/v1/models", headers={k: v for k, v in request.headers.items()
                                                                     if k.lower() in ("authorization", "x-api-key")})
            if r.status_code == 401:
                return front_error(401, "Invalid or missing API key")
            data = r.json()
    for name, m in LLM.models.items():
        data.setdefault("data", []).append({"id": name, "object": "model", "owned_by": "gateway", "name": name,
                                            "description": m.description})
    return JSONResponse(data)


async def llm_front(request: Request) -> Response:
    path = request.url.path
    if path == "/v1/models" and request.method == "GET":
        return await llm_models(request)
    body = await request.body()
    model = None
    if path.startswith("/upstream/"):
        model = path.split("/")[2] if len(path.split("/")) > 2 else None
    elif body and "json" in request.headers.get("content-type", ""):
        with contextlib.suppress(Exception):
            model = json.loads(body).get("model")
    model = str(model) if model else None
    keys = SWAP.keys if SWAP is not None else []
    stack = contextlib.AsyncExitStack()
    try:
        if model and model.lower() in LLM.lookup:
            if not key_ok(request, keys):
                return front_error(401, "Invalid or missing API key")
            w = await stack.enter_async_context(LLM.use(model, client))
            return await forward(w.base, upstream_path(path), request, body, stack)
        if SWAP is None:
            return front_error(503, "no llama-swap behind this front")
        if model and SWAP.knows(model):
            if not key_ok(request, keys):  # before admission: an unauthenticated request mustn't evict anything
                return front_error(401, "Invalid or missing API key")
            if SWAP.current != model or SWAP.state != "ready":
                await admit_swap(model)
            SWAP.inflight[model] += 1
            SCHED.touch(model)

            def done() -> None:
                SWAP.inflight[model] -= 1
                SCHED.touch(model)
            stack.callback(done)
        return await forward(SWAP.url, path, request, body, stack)
    except HTTPException as e:
        await stack.aclose()
        return front_error(e.status_code, str(e.detail), e.headers)
    except BaseException:
        await stack.aclose()
        raise


_embed_cfg = FRONTS_CFG.get("embed") or {}
EMBED_KEYS = (keys_from_env_file((HERE / _embed_cfg["keyFile"]).resolve(), str(_embed_cfg.get("keyVar", "EMBED_API_KEY")))
              if _embed_cfg.get("keyFile") else [])


async def embed_front(request: Request) -> Response:
    path = request.url.path
    loaded = any(c.current is not None for c in EMBED.slots.values())
    if path == "/health" and not loaded:
        return JSONResponse({"status": "ok", "model_loaded": False, "gateway": "loads on the first request"})
    if path != "/health" and not key_ok(request, EMBED_KEYS):
        return front_error(401, "Invalid or missing API key")
    body = await request.body()
    stack = contextlib.AsyncExitStack()
    try:
        w = await stack.enter_async_context(EMBED.use(_embed_cfg.get("model"), client))
        return await forward(w.base, path, request, body, stack)
    except HTTPException as e:
        await stack.aclose()
        return front_error(e.status_code, str(e.detail), e.headers)
    except BaseException:
        await stack.aclose()
        raise


def front_app(handler) -> Starlette:
    return Starlette(routes=[Route("/{path:path}", handler, methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])])


FRONT_APPS = {"llm": front_app(llm_front), "embed": front_app(embed_front)}


class RedactToken(logging.Filter):
    """Uvicorn logs WebSocket URLs, which carry the API key as ?token=; keep it out of the log."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "token=" in message:
            record.msg, record.args = re.sub(r"token=[^&\s\"]+", "token=***", message), ()
        return True


if __name__ == "__main__":
    logging.getLogger("uvicorn.error").addFilter(RedactToken())
    host, _, port = str(RAW_CONFIG.get("listen", "0.0.0.0:1236")).rpartition(":")
    servers = [uvicorn.Server(uvicorn.Config(app, host=os.environ.get("AUDIO_HOST", host or "0.0.0.0"),
                                             port=int(os.environ.get("AUDIO_PORT", port or 1236)),
                                             log_level="info", access_log=False))]
    for front, cfg in FRONTS_CFG.items():
        if front in FRONT_APPS and cfg.get("listen"):
            fhost, _, fport = str(cfg["listen"]).rpartition(":")
            servers.append(uvicorn.Server(uvicorn.Config(FRONT_APPS[front], host=fhost or "0.0.0.0", port=int(fport),
                                                         lifespan="off", log_level="warning", access_log=False)))
            log(f"front {front} on {cfg['listen']}")

    async def serve_all() -> None:
        await asyncio.gather(*(s.serve() for s in servers))

    asyncio.run(serve_all())
