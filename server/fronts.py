"""The LLM, decision and embedding APIs, mounted under /llm, /decision and /embed (and reached through /v1, see
main.py).

  llm       OpenAI-compatible API for the llama-server workers in the llm group. The model comes from the JSON body's
            "model", a form field, ?model=, or the path /upstream/<model>/...; without one, the loaded LLM (if exactly
            one is loaded), else llm.default. Also llama-swap's /running and /unload.
  decision  the same for the decision group: Jev-style models that answer typed questions about a state with
            probabilities (noul, choice, score) rather than chat, through the worker's own /v1/systemone.
  embed     the embedding server, as a worker (GPU, or its CPU variant when there's no room): embed.default.

Each checks the client's API key (llm, decision or embed access) before anything loads.
"""
from __future__ import annotations

import contextlib
import json
import time
from typing import Any

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.applications import Starlette
from starlette.routing import Route

import auth
from core import DECISION, EMBED, LLM, client, record

HOP_HEADERS = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
               "transfer-encoding", "upgrade", "host", "content-length",
               "authorization", "x-api-key"}  # the client's key is Memorize's; workers run without one
CAPTURE_LIMIT = 4 << 20  # bytes of a non-streamed answer kept to read its token counts


def front_error(status: int, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "memorize", "code": status}}, status_code=status,
                        headers=headers)


class Usage:
    """Token counts and timings from a llama-server answer: `usage` (OpenAI's, or the decision API's input_tokens and
    output_tokens) and `timings` (llama.cpp), streamed (server-sent events) or not."""

    def __init__(self, streamed: bool) -> None:
        self.streamed = streamed
        self.buf = b""
        self.size = 0
        self.tokens_in: int | None = None
        self.tokens_out: int | None = None
        self.gen_ms: float | None = None
        self.first_at: float | None = None

    def _read(self, obj: Any) -> None:
        if not isinstance(obj, dict):
            return
        u = obj.get("usage")
        if isinstance(u, dict):
            self.tokens_in = u.get("prompt_tokens", u.get("input_tokens", self.tokens_in))
            self.tokens_out = u.get("completion_tokens", u.get("output_tokens", self.tokens_out))
        t = obj.get("timings")
        if isinstance(t, dict):
            self.tokens_in = t.get("prompt_n", self.tokens_in) if self.tokens_in is None else self.tokens_in
            self.tokens_out = t.get("predicted_n", self.tokens_out)
            self.gen_ms = t.get("predicted_ms", self.gen_ms)

    def feed(self, chunk: bytes) -> None:
        if self.first_at is None and chunk.strip():
            self.first_at = time.monotonic()
        if self.streamed:
            self.buf += chunk
            *lines, self.buf = self.buf.split(b"\n")
            for line in lines:
                if line.startswith(b"data:") and (b'"usage"' in line or b'"timings"' in line):
                    with contextlib.suppress(ValueError):
                        self._read(json.loads(line[5:]))
        elif self.size < CAPTURE_LIMIT:
            self.buf += chunk
            self.size += len(chunk)

    def finish(self) -> None:
        if not self.streamed and self.buf:
            with contextlib.suppress(ValueError):
                self._read(json.loads(self.buf))
        self.buf = b""


def kind_of(path: str) -> str:
    for part, kind in (("systemone", "decision"), ("decisions", "decision"), ("chat/completions", "chat"), ("completions", "completion"), ("completion", "completion"),
                       ("embeddings", "embeddings"), ("embed", "embed"), ("rerank", "rerank")):
        if path.rstrip("/").endswith(part):
            return kind
    return path


async def forward(base: str, path: str, request: Request, body: bytes, stack: contextlib.AsyncExitStack,
                  model: str, key: auth.Key, t0: float, ready: float) -> Response:
    """Stream a request to `base` and its answer back, then record it. `stack` (the held worker) closes when the
    answer ends."""
    url = base + path + (f"?{request.url.query}" if request.url.query else "")
    headers = [(k, v) for k, v in request.headers.items() if k.lower() not in HOP_HEADERS]
    kind = kind_of(path)
    try:
        up = await client.send(client.build_request(request.method, url, headers=headers, content=body), stream=True)
    except httpx.HTTPError as e:
        await stack.aclose()
        record(model, kind, False, t0, ready, key=key, error=f"{type(e).__name__}: {e}")
        return front_error(502, f"{model} unreachable: {type(e).__name__}: {e}")
    stack.push_async_callback(up.aclose)
    out_headers = {k: v for k, v in up.headers.items() if k.lower() not in HOP_HEADERS}
    usage = Usage("text/event-stream" in up.headers.get("content-type", ""))
    track = request.method == "POST"  # GETs (/props, /slots, health checks) aren't requests worth counting

    async def stream():
        ok = False
        try:
            async for chunk in up.aiter_raw():
                usage.feed(chunk)
                yield chunk
            ok = up.status_code < 400
        finally:
            await stack.aclose()
            if track:
                usage.finish()
                size = (f"{usage.tokens_in} → {usage.tokens_out} tokens" if usage.tokens_out is not None
                        else f"{len(body) / 1024:.0f} KB")
                record(model, kind, ok, t0, ready, first_at=usage.first_at if usage.streamed else None, size=size,
                       key=key, tokens_in=usage.tokens_in, tokens_out=usage.tokens_out, gen_ms=usage.gen_ms,
                       error=None if ok else f"HTTP {up.status_code}")

    return StreamingResponse(stream(), status_code=up.status_code, headers=out_headers)


def upstream_path(path: str) -> str:
    """/upstream/<model>/rest -> /rest (llama-swap's direct route to one model's server)."""
    parts = path.split("/", 3)
    return "/" + parts[3] if len(parts) > 3 else "/"


CONTAINERS = {"llm": LLM, "decision": DECISION, "embed": EMBED}


def model_list(key: auth.Key, group: str = "llm") -> dict:
    return {"object": "list",
            "data": [model_entry(group, n) for n in CONTAINERS[group].models if key.allows(group, n)]}


def model_entry(group: str, name: str) -> dict:
    """An LLM, decision or embedding model as /v1/models lists it. `type` isn't OpenAI's: it says which API serves
    the model."""
    container = CONTAINERS[group]
    m = container.models[name]
    entry = {"id": name, "object": "model", "owned_by": "memorize", "created": int(time.time()), "type": group,
             "name": name, "description": m.description, "aliases": m.aliases, "default": name == container.default,
             "loaded": container.is_loaded(name)}
    if group != "embed" and (ctx := context_of(m.cmd)):
        entry["context_length"] = ctx  # what llama-server is started with (-c), so clients needn't load it for /props
    return entry


def context_of(cmd: list[str]) -> int | None:
    for i, arg in enumerate(cmd[:-1]):
        if arg in ("-c", "--ctx-size"):
            with contextlib.suppress(ValueError):
                return int(cmd[i + 1]) or None
    return None


def route_path(request: Request) -> str:
    """The path below where the front is mounted: /v1/chat/completions for /llm/v1/chat/completions."""
    return "/" + request.path_params.get("path", "")


async def requested_model(request: Request, path: str, body: bytes) -> str | None:
    if path.startswith("/upstream/"):
        return path.split("/")[2] or None
    if request.query_params.get("model"):
        return request.query_params["model"]
    ctype = request.headers.get("content-type", "")
    if body and "json" in ctype:
        with contextlib.suppress(Exception):
            value = json.loads(body).get("model")
            return str(value) if value else None
    if body and "multipart/form-data" in ctype:
        form = await request.form()
        value = form.get("model")
        await form.close()
        return value if isinstance(value, str) and value else None
    return None


async def llm_front(request: Request, path: str | None = None, group: str = "llm",
                    also: tuple[str, ...] = ()) -> Response:
    """A llama-server group's API. A named model of one of the `also` groups is served too (/v1 serves both LLMs
    and decision models); the rest (the default model, /running, /unload) is `group`'s."""
    path = path or route_path(request)
    method = request.method
    container = CONTAINERS[group]
    try:
        if path == "/health":
            return JSONResponse({"status": "ok"})
        if path in ("/v1/models", "/models") and method == "GET":
            return JSONResponse(model_list(auth.require(request, group), group))
        if path == "/running":
            auth.require(request, group)
            return JSONResponse({"running": [{"model": n, "state": "ready"} for n in container.loaded()]})
        if path == "/unload":  # llama-swap's: unload every model of the group this key may use
            key = auth.require(request, group)
            for slot in container.slots.values():
                if slot.current is not None and key.allows(group, slot.current.name) and not slot.current.inflight:
                    await slot.unload(f"{group} /unload by key {key.name}")
            return JSONResponse({"msg": "ok"})
        body = await request.body()
        requested = await requested_model(request, path, body)
        if requested:
            name = None
            for g in (group, *also):
                if (name := CONTAINERS[g].lookup.get(requested.lower())) is not None:
                    group, container = g, CONTAINERS[g]
                    break
            if name is None:
                auth.require(request, group)
                return front_error(404, f"unknown model '{requested}'; see /v1/models")
        else:
            loaded = container.loaded()
            name = loaded[0] if len(loaded) == 1 else container.default
            if name is None:
                return front_error(400, "say which model to use")
        key = auth.require(request, group, name)  # before anything loads
    except HTTPException as e:
        return front_error(e.status_code, str(e.detail), e.headers)
    t0 = time.monotonic()
    stack = contextlib.AsyncExitStack()
    try:
        w = await stack.enter_async_context(container.use(name))
        target = upstream_path(path) if path.startswith("/upstream/") else path
        return await forward(w.base, target, request, body, stack, w.name, key, t0, time.monotonic())
    except HTTPException as e:
        await stack.aclose()
        record(name, kind_of(path), False, t0, key=key, error=str(e.detail))
        return front_error(e.status_code, str(e.detail), e.headers)
    except BaseException:
        await stack.aclose()
        raise


def batch_size(body: bytes) -> int:
    """How many inputs an embedding request carries: native `inputs`, OpenAI's `input`, llama.cpp's `content` list or
    `image_data`."""
    try:
        data = json.loads(body) if body else None
    except ValueError:
        return 0
    if not isinstance(data, dict):
        return 0
    for field in ("inputs", "input", "content", "image_data"):
        value = data.get(field)
        if isinstance(value, list):
            return len(value)
    return 1 if data.get("input") or data.get("content") else 0


async def embed_front(request: Request, path: str | None = None) -> Response:
    path = path or route_path(request)
    if path in ("/v1/models", "/models") and request.method == "GET":
        try:
            return JSONResponse(model_list(auth.require(request, "embed"), "embed"))
        except HTTPException as e:
            return front_error(e.status_code, str(e.detail), e.headers)
    loaded = bool(EMBED.loaded())
    if path == "/health" and not loaded:
        return JSONResponse({"status": "ok", "model_loaded": False, "memorize": "loads on the first request"})
    name = EMBED.resolve(None)
    try:
        key = auth.require(request, "embed", name) if path != "/health" else None
    except HTTPException as e:
        return front_error(e.status_code, str(e.detail), e.headers)
    body = await request.body()
    t0 = time.monotonic()
    stack = contextlib.AsyncExitStack()
    try:
        w = await stack.enter_async_context(EMBED.use(name, batch_size(body)))
        if key is None:  # /health while loaded: pass it on, uncounted
            r = await client.get(w.base + path)
            await stack.aclose()
            return Response(r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))
        return await forward(w.base, path, request, body, stack, w.name, key, t0, time.monotonic())
    except HTTPException as e:
        await stack.aclose()
        return front_error(e.status_code, str(e.detail), e.headers)
    except BaseException:
        await stack.aclose()
        raise


def front_app(handler) -> Starlette:
    return Starlette(routes=[Route("/{path:path}", handler, methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])])


async def decision_front(request: Request) -> Response:
    return await llm_front(request, group="decision")


FRONT_APPS = {"llm": front_app(llm_front), "decision": front_app(decision_front), "embed": front_app(embed_front)}
