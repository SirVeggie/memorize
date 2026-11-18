"""The web UI (/ui) and its API: login, status, loading and unloading models, sets, and API keys."""
from __future__ import annotations

import asyncio
import os
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

import auth
import scheduler
from core import (ALL_CATEGORIES, CATEGORIES, LOAD_LOCK, POST, RAW_CONFIG, RECENT, SCHED, SERVER, Category,
                  ModelConfig, admit_model, evict, log, measure_units, model_loaded, stats, warm_set)
from machine import GPU, process_tree, psutil, ram_of

router = APIRouter()
UI_DIR = SERVER / "ui"


@router.get("/", include_in_schema=False)
def root() -> Response:
    return Response(status_code=307, headers={"Location": "/ui"})


@router.get("/ui", include_in_schema=False)
def ui() -> Response:
    """The web UI. The page holds no data itself: it logs in and calls /admin/*."""
    return FileResponse(UI_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@router.get("/ui/{name}", include_in_schema=False)
def ui_file(name: str) -> Response:
    path = (UI_DIR / name).resolve()
    if path.parent != UI_DIR or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, headers={"Cache-Control": "no-cache"})


# ---- login ------------------------------------------------------------------ #
class Password(BaseModel):
    password: str
    new_password: str | None = None


def session_cookie(response: Response, request: Request, token: str) -> None:
    secure = request.headers.get("x-forwarded-proto") == "https" or request.url.scheme == "https"
    response.set_cookie(auth.COOKIE, token, max_age=auth.SESSION_DAYS * 86400, httponly=True, samesite="strict",
                        secure=secure, path="/")


@router.get("/auth/state")
def auth_state(request: Request) -> dict:
    return {"logged_in": auth.LOGIN.valid(request.cookies.get(auth.COOKIE)), "has_password": auth.LOGIN.has_password,
            "can_setup": not auth.LOGIN.has_password and auth.is_local_direct(request)}


@router.post("/auth/setup")
def auth_setup(body: Password, request: Request) -> Response:
    """The first password, only from this machine itself."""
    if auth.LOGIN.has_password:
        raise HTTPException(409, "a password is set already; log in and change it there")
    if not auth.is_local_direct(request):
        raise HTTPException(403, "set the first password on the server itself (http://localhost:1236/ui)")
    auth.LOGIN.set_password(body.password)
    log("web UI password set")
    response = JSONResponse({"ok": True})
    session_cookie(response, request, auth.LOGIN.open_session(request))
    return response


@router.post("/auth/login")
async def auth_login(body: Password, request: Request) -> Response:
    ip = auth.client_ip(request)
    if auth.LOGIN.throttled(ip):
        raise HTTPException(429, "too many wrong passwords; try again in a few minutes")
    if not auth.LOGIN.verify(body.password):
        auth.LOGIN.failed(ip)
        log(f"wrong web UI password from {ip}")
        await asyncio.sleep(1)
        raise HTTPException(401, "wrong password")
    response = JSONResponse({"ok": True})
    session_cookie(response, request, auth.LOGIN.open_session(request))
    return response


@router.post("/auth/logout")
def auth_logout(request: Request) -> Response:
    auth.LOGIN.close_session(request.cookies.get(auth.COOKIE))
    response = JSONResponse({"ok": True})
    response.delete_cookie(auth.COOKIE, path="/")
    return response


@router.post("/auth/password")
def auth_password(body: Password, request: Request) -> Response:
    auth.require_admin(request)
    if not auth.LOGIN.verify(body.password):
        raise HTTPException(401, "the current password is wrong")
    auth.LOGIN.set_password(body.new_password or "")  # logs out every session, then this one logs back in
    response = JSONResponse({"ok": True})
    session_cookie(response, request, auth.LOGIN.open_session(request))
    return response


# ---- status ----------------------------------------------------------------- #
def model_status(cat: Category, m: ModelConfig, gpu: dict[str, Any]) -> dict[str, Any]:
    now = time.monotonic()
    worker_name = cat.worker_name(m.name)
    w = cat.current if cat.current is not None and cat.current.name == worker_name else None
    s = stats(m.name)
    fp = SCHED.footprint(worker_name)
    item: dict[str, Any] = {
        "name": m.name, "group": m.category, "slot": cat.name, "base": m.base, "post": m.post,
        "aliases": m.aliases, "description": m.description, "default_ttl": m.ttl,
        "default": m.name == (CATEGORIES[m.category].default if m.category in CATEGORIES else m.name),
        "fallback": m.fallback, "sets": [x.name for x in SCHED.sets_of(m.name)],
        "footprint": {"vram": fp[0], "source": fp[2]},
        "state": "unloaded", "load_error": cat.load_error.get(worker_name),
        "stats": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()
                  if k not in ("first_sum", "first_n", "gen_ms", "gen_tokens")}
                 | {"first_ms": round(s["first_sum"] / s["first_n"] * 1000) if s["first_n"] else None,
                    "rtf": round(s["busy_s"] / s["audio_s"], 3) if s["audio_s"] else None,
                    "tok_s": round(s["gen_tokens"] / s["gen_ms"] * 1000, 1) if s["gen_ms"] else None},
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
                     "on_full": s.on_full, "live": s.live, "warm": s.warm, "description": s.description, "members": members,
                     "ceiling": s.vram_ceiling})
    return {
        "budget": {"ceiling": SCHED.vram_ceiling, "used": used, "ours": ours, "others": max(0, used - ours),
                   "free": SCHED.vram_ceiling - used, "ram_reserve": SCHED.ram_reserve,
                   "units": [{"name": u.name, "slot": u.slot, "vram": u.vram, "ram": u.ram, "inflight": u.inflight,
                              "rank": SCHED.rank(u.name, now)[0], "protected": SCHED.rank(u.name, now)[1]} for u in units]},
        "sets": sets, "decisions": list(SCHED.decisions)[:80], "loading": LOAD_LOCK.locked(),
    }


@router.get("/admin/status")
async def admin_status(request: Request) -> dict:
    auth.require_admin(request)
    gpu = await GPU.read()
    groups = []
    for group in CATEGORIES.values():
        models = [model_status(group.slot_of[n], m, gpu) for n, m in group.models.items()]
        groups.append({"group": group.name, "default": group.default, "models": models})
    groups.append({"group": "post", "default": None,
                   "models": [model_status(cat, m, gpu) for cat in POST.values() for m in cat.models.values()]})
    mine = [p for c in ALL_CATEGORIES if c.current is not None and c.current.alive() for p in process_tree(c.current.proc.pid)]
    system: dict[str, Any] = {"gpu": {k: v for k, v in gpu.items() if k != "per_pid"}}
    system["gpu"]["memorize"] = sum(gpu.get("per_pid", {}).get(p, 0) for p in mine) if gpu.get("per_pid") else None
    if psutil is not None:
        vm = psutil.virtual_memory()
        system["ram"] = {"total": vm.total, "used": vm.total - vm.available, "memorize": ram_of([os.getpid(), *mine])}
        system["cpu"] = psutil.cpu_percent(interval=None)
    return {"system": system, "groups": groups, "recent": list(RECENT)[:100], "config_ttl": RAW_CONFIG.get("ttl", 0),
            "scheduler": await scheduler_status(gpu)}


# ---- models and sets -------------------------------------------------------- #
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


@router.post("/admin/load")
async def admin_load(body: AdminModel, request: Request) -> dict:
    """Start loading a model (in the background; the status shows "loading") and optionally set its idle timer.
    It goes through the scheduler like any request: it may evict others, or be refused (shown in the decision log)."""
    who = auth.require_admin(request)
    cat, name = admin_category(body.model)

    async def load() -> None:
        try:
            await admit_model(cat, name, fallbacks=False)
            if body.ttl is not None and cat.current is not None:
                cat.current.ttl = max(0.0, body.ttl)
        except Exception as e:
            log(f"loading {name} from the {who} failed: {getattr(e, 'detail', e)}")

    asyncio.create_task(load())
    await asyncio.sleep(0.05)
    return {"loading": cat.worker_name(name)}


@router.post("/admin/unload")
async def admin_unload(body: AdminModel, request: Request) -> dict:
    who = auth.require_admin(request)
    cat, name = admin_category(body.model)
    if cat.is_loaded(name):
        await cat.unload()
        SCHED.log("unloaded", cat.worker_name(name), f"from the {who}")
    return {"unloaded": cat.worker_name(name)}


@router.post("/admin/ttl")
async def admin_ttl(body: AdminModel, request: Request) -> dict:
    """Change the idle timer of a loaded model (until it unloads; the next load uses the configured ttl)."""
    auth.require_admin(request)
    cat, name = admin_category(body.model)
    if not cat.is_loaded(name) or cat.current is None:
        raise HTTPException(409, f"{name} is not loaded")
    cat.current.ttl = cat.current.cfg.ttl if body.ttl is None else max(0.0, body.ttl)
    cat.current.last_used = time.monotonic()  # the new timer counts from now
    return {"model": cat.current.name, "ttl": cat.current.ttl}


class AdminSet(BaseModel):
    name: str
    active: bool


@router.post("/admin/sets")
async def admin_sets(body: AdminSet, request: Request) -> dict:
    """Pin a set (it counts as in use, so lower priorities can't evict it, and its members load now, evicting what
    they may) or release it (unpinned; its members unload unless another set in use needs them)."""
    who = auth.require_admin(request)
    s = SCHED.sets.get(body.name)
    if s is None:
        raise HTTPException(404, f"unknown set '{body.name}'")
    SCHED.set_pinned(s.name, body.active)
    if body.active:
        SCHED.log("pinned", s.name, f"from the {who}")
        asyncio.create_task(warm_set(s.name, [alts for i, alts in enumerate(s.members) if i not in s.optional],
                                     only_idle=False))
    else:
        SCHED.log("released", s.name, f"from the {who}")
        now = time.monotonic()
        units, _ = await measure_units(fresh=False)
        for u in units:
            needed = any(o is not s and SCHED.set_state(o, now) != "idle" for o in SCHED.sets_of(u.name))
            if s.contains(u.name) and not u.inflight and not needed:
                async with LOAD_LOCK:
                    await evict([u], f"{s.name} released")
    return {"set": s.name, "pinned": body.active}


# ---- API keys --------------------------------------------------------------- #
class NewKey(BaseModel):
    name: str
    access: dict[str, Any] = {}
    admin: bool = False


class KeyChange(BaseModel):
    name: str | None = None
    access: dict[str, Any] | None = None
    admin: bool | None = None
    disabled: bool | None = None
    reset_stats: bool | None = None


@router.get("/admin/keys")
def admin_keys(request: Request) -> dict:
    auth.require_admin(request)
    catalog = {g: [{"name": n, "description": m.description} for n, m in group.models.items()]
               for g, group in CATEGORIES.items()}
    return {"keys": [k.public() for k in sorted(auth.KEYS.keys.values(), key=lambda k: k.created)], "models": catalog}


@router.post("/admin/keys")
def admin_key_create(body: NewKey, request: Request) -> dict:
    who = auth.require_admin(request)
    secret, key = auth.KEYS.create(body.name, body.access, body.admin)
    log(f"API key '{key.name}' created from the {who}")
    return {"secret": secret, "key": key.public()}


@router.post("/admin/keys/{key_id}")
def admin_key_update(key_id: str, body: KeyChange, request: Request) -> dict:
    auth.require_admin(request)
    return {"key": auth.KEYS.update(key_id, body.model_dump(exclude_none=True)).public()}


@router.delete("/admin/keys/{key_id}")
def admin_key_delete(key_id: str, request: Request) -> dict:
    who = auth.require_admin(request)
    name = auth.KEYS.get(key_id).name
    auth.KEYS.delete(key_id)
    log(f"API key '{name}' deleted from the {who}")
    return {"deleted": key_id}
