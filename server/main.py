"""Memorize: one server for the local AI models on this machine (speech to text, text to speech, LLMs, embeddings).

It starts each model on demand, unloads it when idle, and decides what may hold GPU memory at the same time
(core.py, scheduler.py). Ports (config.yaml):
  listen        (1236) everything: /stt/v1, /tts/v1 (speech.py), /llm/v1, /embed/v1 (fronts.py), all of them under
                /v1 too, and the web UI at /ui with its API (admin.py)
  fronts.llm    (1234) the LLM API alone (llama-swap's old port)
  fronts.embed  (8100) the embedding API alone (sv-embed's old port)

Run:  python server/main.py
      python server/main.py set-password     set the web UI password
"""
from __future__ import annotations

import asyncio
import contextlib
import getpass
import logging
import os
import re
import sys
import time

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response

import admin
import auth
import core
import fronts
import speech
from core import ALL_CATEGORIES, EMBED, LLM, RAW_CONFIG, STT, TTS, log


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI):
    tasks = [asyncio.create_task(t()) for t in (core.idle_reaper, core.preload, core.keep_warm, core.monitor)]
    try:
        yield
    finally:
        for t in tasks:
            t.cancel()
        for cat in ALL_CATEGORIES:
            await cat.unload()
        core.SCHED.checkpoint()
        auth.KEYS.save_if_dirty()
        await core.client.aclose()


app = FastAPI(title="Memorize", lifespan=lifespan)
app.include_router(admin.router)
app.include_router(speech.router)


# ---- /v1: every API in one place, told apart by the path, as in OpenAI's API ------------------------------------ #
TYPES = ("llm", "embed", "stt", "tts")


def typed_models(key: auth.Key, types: tuple[str, ...]) -> list[dict]:
    data = []
    for t in types:
        if t in ("stt", "tts"):
            data += speech.model_list(STT if t == "stt" else TTS, key)["data"]
        elif t == "llm":
            data += fronts.model_list(key)["data"]
        else:
            data += fronts.embed_model_list(key)["data"]
    return data


@app.get("/v1/models")
def all_models(request: Request, type: str | None = None) -> dict:
    """Every model this key may use, each with a `type` (llm, embed, stt, tts; not OpenAI's): ?type=stt,tts lists
    only those."""
    wanted = tuple(t for t in TYPES if t in type.split(",")) if type else TYPES
    return {"object": "list", "data": typed_models(auth.require_any(request), wanted)}


@app.get("/v1/models/{model_id:path}")
def one_model(model_id: str, request: Request) -> dict:
    for t, container in (("llm", LLM), ("embed", EMBED), ("stt", STT), ("tts", TTS)):
        name = container.lookup.get(model_id.lower())
        if name is not None:
            auth.require(request, t, name)
            return speech.model_detail(container, model_id) if t in ("stt", "tts") else fronts.model_entry(t, name)
    auth.require_any(request)
    raise HTTPException(404, f"unknown model '{model_id}'; see /v1/models")


@app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"])
async def v1(path: str, request: Request) -> Response:
    """The rest of /v1: embeddings to the embedding server, everything else (chat, completions, ...) to the LLMs.
    Speech has its own /v1/audio/... routes (speech.py)."""
    if path.rstrip("/") == "embeddings":
        return await fronts.embed_front(request, "/v1/embeddings")
    return await fronts.llm_front(request, "/v1/" + path)


app.mount("/llm", fronts.FRONT_APPS["llm"])
app.mount("/embed", fronts.FRONT_APPS["embed"])


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "stt": STT.current.name if STT.current else None,
        "tts": TTS.current.name if TTS.current else None,
        "loaded": {g: group.loaded() for g, group in core.CATEGORIES.items()},  # every slot's model
    }


@app.get("/running")
def running(request: Request) -> dict:
    p = auth.require_admin(request, "stats", "included")
    now = time.monotonic()
    return {
        "keep_warm": {"enabled": core.WARM_ENABLED, "active": now < core.warm_until,
                      "remaining_s": round(max(0.0, core.warm_until - now), 1)},
    } | {
        cat.name: {
            "model": cat.current.name,
            "port": cat.current.port,
            "alive": cat.current.alive(),
            "inflight": cat.current.inflight,
            "idle_s": round(now - cat.current.last_used, 1),
            "uptime_s": round(now - cat.current.started_at, 1) if cat.current.started_at else 0,
        }
        for cat in ALL_CATEGORIES
        if cat.current is not None and p.covers("stats", core.group_of(cat.current.name), cat.current.name)
    }


@app.post("/unload")
async def unload(request: Request, category: str | None = None) -> dict:
    p = auth.require_admin(request, "models", "included")  # only the models this caller may control
    for cat in ALL_CATEGORIES:  # "stt" also unloads the stt slots ("stt:<slot>"); "stt:<slot>" just that one
        if category is None or cat.name == category or cat.name.split(":")[0] == category:
            if cat.current is not None and p.covers("models", core.group_of(cat.current.name), cat.current.name):
                await cat.unload()
    return health()


class RedactToken(logging.Filter):
    """Uvicorn logs WebSocket URLs, which carry the API key as ?token=; keep it out of the log."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "token=" in message:
            record.msg, record.args = re.sub(r"token=[^&\s\"]+", "token=***", message), ()
        return True


def set_password() -> None:
    first = getpass.getpass("New web UI password: ")
    if first != getpass.getpass("Again: "):
        sys.exit("The passwords differ.")
    auth.LOGIN.set_password(first)
    print("Password set. Restart Memorize if it's running (it keeps the old login state until then).")


def serve() -> None:
    logging.getLogger("uvicorn.error").addFilter(RedactToken())
    host, _, port = str(RAW_CONFIG.get("listen", "0.0.0.0:1236")).rpartition(":")
    servers = [uvicorn.Server(uvicorn.Config(app, host=os.environ.get("MEMORIZE_HOST", host or "0.0.0.0"),
                                             port=int(os.environ.get("MEMORIZE_PORT", port or 1236)),
                                             log_level="info", access_log=False))]
    for front, cfg in fronts.FRONTS_CFG.items():
        if front in fronts.FRONT_APPS and cfg.get("listen"):
            fhost, _, fport = str(cfg["listen"]).rpartition(":")
            servers.append(uvicorn.Server(uvicorn.Config(fronts.FRONT_APPS[front], host=fhost or "0.0.0.0", port=int(fport),
                                                         lifespan="off", log_level="warning", access_log=False)))
            log(f"front {front} on {cfg['listen']}")
    if not auth.LOGIN.has_password:
        log(f"no web UI password yet: open http://localhost:{port or 1236}/ui on this machine to set one")

    async def serve_all() -> None:
        await asyncio.gather(*(s.serve() for s in servers))

    asyncio.run(serve_all())


if __name__ == "__main__":
    if sys.argv[1:] == ["set-password"]:
        set_password()
    else:
        serve()
