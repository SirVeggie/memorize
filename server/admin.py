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
import reserve
import scheduler
from core import (ALL_CATEGORIES, CATEGORIES, CONFIG_STATE, LOAD_LOCK, POST, RAW_CONFIG, RECENT, RESERVE, SCHED, SERVER,
                  Category, ModelConfig, admit_model, evict, group_of, launch_spec, log, measure_units, model_loaded,
                  reclaim, reload_config, reserve_vram,
                  resize_reservation,
                  stats, warm_set)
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


def logged_in(request: Request) -> Response:
    """A new session, as a cookie and in the body (the page sends it back in X-Memorize-Session, for browsers that
    drop the cookie)."""
    token = auth.LOGIN.open_session(request)
    response = JSONResponse({"ok": True, "session": token})
    secure = request.headers.get("x-forwarded-proto") == "https" or request.url.scheme == "https"
    response.set_cookie(auth.COOKIE, token, max_age=auth.SESSION_DAYS * 86400, httponly=True, samesite="lax",
                        secure=secure, path="/")
    return response


@router.get("/auth/state")
def auth_state(request: Request) -> dict:
    return {"logged_in": auth.LOGIN.valid(auth.session_of(request)), "has_password": auth.LOGIN.has_password,
            "can_setup": not auth.LOGIN.has_password and auth.is_local_direct(request)}


@router.post("/auth/setup")
def auth_setup(body: Password, request: Request) -> Response:
    """The first password, only from this machine itself."""
    if auth.LOGIN.has_password:
        raise HTTPException(409, "a password is set already; log in and change it there")
    if not auth.is_local_direct(request):
        raise HTTPException(403, "set the first password on the server itself (http://localhost:6366/ui)")
    auth.LOGIN.set_password(body.password)
    log("web UI password set")
    return logged_in(request)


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
    return logged_in(request)


@router.post("/auth/logout")
def auth_logout(request: Request) -> Response:
    auth.LOGIN.close_session(request.headers.get(auth.SESSION_HEADER))
    auth.LOGIN.close_session(request.cookies.get(auth.COOKIE))
    response = JSONResponse({"ok": True})
    response.delete_cookie(auth.COOKIE, path="/")
    return response


@router.post("/auth/password")
def auth_password(body: Password, request: Request) -> Response:
    auth.require_admin(request, "keys", "write")
    if not auth.LOGIN.verify(body.password):
        raise HTTPException(401, "the current password is wrong")
    auth.LOGIN.set_password(body.new_password or "")  # logs out every session, then this one logs back in
    return logged_in(request)


# ---- status ----------------------------------------------------------------- #
def model_status(cat: Category, m: ModelConfig, gpu: dict[str, Any]) -> dict[str, Any]:
    now = time.monotonic()
    worker_name = cat.worker_name(m.name)
    w = cat.current if cat.current is not None and cat.current.name == worker_name else None
    s = stats(m.name)
    fp = SCHED.footprint(worker_name)
    item: dict[str, Any] = {
        "name": m.name, "group": m.category, "slot": cat.name, "base": m.base, "post": m.post,
        "aliases": m.aliases, "description": m.description, "default_ttl": m.ttl, "timer": SCHED.timers.get(worker_name),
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
            "ttl": w.ttl, "unload_in_s": None if (left := w.unload_in()) is None else round(left),
            "load_s": round(w.load_s, 1), "vram": vram, "ram": ram_of(pids), "over": w.over,
            # started from an older config: a reload (unload, then load) applies the new one
            "stale": worker_name in cat.models and launch_spec(w.cfg) != launch_spec(cat.models[worker_name]),
        })
    return item


def visible(p: auth.Principal, area: str = "stats"):
    """A test for which models `p` sees in `area` (stats: everything shown; models: what it may control)."""
    return lambda name: p.covers(area, group_of(name), name)


async def scheduler_status(gpu: dict[str, Any], sees, p: auth.Principal) -> dict[str, Any]:
    """The budget, sets and decisions, limited to the models `sees` allows. Memory of models it doesn't see counts as
    other apps' use, and sets with none of its models are left out. VRAM reservations: all with stats "all", else the
    caller's own."""
    now = time.monotonic()
    units, _ = await measure_units(fresh=False)
    units = [u for u in units if sees(u.name)]
    used = gpu.get("used") or 0
    ours = sum(u.vram for u in units)
    sets = []
    for s in sorted(SCHED.sets.values(), key=lambda s: -s.priority):
        members = []
        for i, alts in enumerate(s.members):
            loaded = next((a for a in alts if "*" not in a and model_loaded(a) and sees(a)), None)
            if loaded is None:
                loaded = next((u.name for u in units if any(scheduler.fnmatch.fnmatchcase(u.name, a) for a in alts)), None)
            members.append({"alternatives": [a for a in alts if "*" in a or sees(a)], "optional": i in s.optional,
                            "loaded": loaded})
        if not any(sees(n) for g in CATEGORIES.values() for n in g.models if s.contains(n)):
            continue
        members = [m for m in members if m["alternatives"]]
        sets.append({"name": s.name, "priority": s.priority, "state": SCHED.set_state(s, now), "pinned": s.name in SCHED.pinned,
                     "on_full": s.on_full, "live": s.live, "warm": s.warm, "description": s.description, "members": members,
                     "ceiling": s.vram_ceiling})
    per = gpu.get("per_pid") or {}
    reservations = [r.public(per, SCHED.reserve_priority[r.level]) for r in RESERVE.items.values()
                    if p.level("stats") == "all" or (p.key is not None and r.key == p.key.name)]
    processes = other_processes(per, used) if p.level("stats") == "all" else []
    return {
        "budget": {"ceiling": SCHED.vram_ceiling, "used": used, "ours": ours, "others": max(0, used - ours),
                   "reserved": SCHED.reserved, "processes": processes, "free": SCHED.vram_ceiling - used - SCHED.reserved,
                   "ram_reserve": SCHED.ram_reserve,
                   "units": [{"name": u.name, "slot": u.slot, "vram": u.vram, "ram": u.ram, "inflight": u.inflight,
                              "rank": SCHED.rank(u.name, now)[0], "protected": SCHED.rank(u.name, now)[1]} for u in units]},
        "reservations": reservations, "sets": sets, "decisions": [d for d in list(SCHED.decisions)[:80] if sees(d["model"])],
        "loading": LOAD_LOCK.locked(),
    }


def other_processes(per: dict[int, int], used: int) -> list[dict[str, Any]]:
    """The card's other users, biggest first (the detail behind "other apps"), and what no process accounts for: the
    driver's own reserve and memory it doesn't assign. Memorize's own helpers (the GPU warmer) are marked as such."""
    models = {pid for c in ALL_CATEGORIES if c.current is not None and c.current.alive()
              for pid in process_tree(c.current.proc.pid)}
    own = set(process_tree(os.getpid()))
    out = []
    for pid, vram in per.items():
        if pid in models or vram <= 0:
            continue
        try:
            name = psutil.Process(pid).name() if psutil is not None else str(pid)
        except psutil.Error:
            name = "exited"
        out.append({"pid": pid, "name": name, "vram": vram, "memorize": pid in own, "reservation": RESERVE.owner(pid)})
    out.sort(key=lambda x: -x["vram"])
    if per:
        out.append({"pid": None, "name": "driver and unassigned", "vram": max(0, used - sum(per.values())),
                    "memorize": False, "reservation": None})
    return out


@router.get("/admin/status")
async def admin_status(request: Request) -> dict:
    """Everything the web UI shows. A key with stats "included" sees only the models it may use, their requests (other
    keys' names hidden) and decisions; system memory and GPU totals are shown either way."""
    p = auth.require_admin(request, "stats", "included")
    sees = visible(p)
    gpu = await GPU.read()
    groups = []
    for group in CATEGORIES.values():
        models = [model_status(group.slot_of[n], m, gpu) for n, m in group.models.items() if sees(n)]
        groups.append({"group": group.name, "default": group.default, "models": models})
    groups.append({"group": "post", "default": None,
                   "models": [model_status(cat, m, gpu) for cat in POST.values() for m in cat.models.values() if sees(m.name)]})
    mine = [pid for c in ALL_CATEGORIES if c.current is not None and c.current.alive() and sees(c.current.name)
            for pid in process_tree(c.current.proc.pid)]
    system: dict[str, Any] = {"gpu": {k: v for k, v in gpu.items() if k != "per_pid"}}
    system["gpu"]["memorize"] = sum(gpu.get("per_pid", {}).get(p, 0) for p in mine) if gpu.get("per_pid") else None
    if psutil is not None:
        vm = psutil.virtual_memory()
        system["ram"] = {"total": vm.total, "used": vm.total - vm.available, "memorize": ram_of([os.getpid(), *mine])}
        system["cpu"] = psutil.cpu_percent(interval=None)
    recent = [r for r in list(RECENT)[:100] if sees(r["model"])]
    if p.level("stats") != "all":
        recent = [r | {"key": r["key"] if r["key"] == p.key.name else ("another key" if r["key"] else None)} for r in recent]
    config = {"error": CONFIG_STATE["error"], "restart": CONFIG_STATE["restart"]} if p.level("models") == "all" else {}
    return {"system": system, "groups": groups, "recent": recent, "config_ttl": RAW_CONFIG.get("ttl", 0), "config": config,
            "scheduler": await scheduler_status(gpu, sees, p), "access": access_of(p)}


def access_of(p: auth.Principal) -> dict[str, Any]:
    """What the caller may do, so a client can hide what it can't use."""
    return {"who": p.who, "admin": {area: p.level(area) for area in auth.ADMIN_LEVELS}}


# ---- models and sets -------------------------------------------------------- #
class AdminModel(BaseModel):
    model: str
    ttl: float | None = None  # idle seconds before unloading; 0 = never; None = the model's configured ttl
    force: bool = False  # load: past the ceiling, without evicting anything; fails if the card runs out


def admin_category(model: str, p: auth.Principal) -> tuple[Category, str]:
    """The slot serving `model`, if `p` may control it (model control "all", or "included" and the key may use it)."""
    for group in CATEGORIES.values():
        name = group.lookup.get(model.lower())
        if name is not None:
            cat = group.slot_of[name]
            break
    else:
        if model not in POST:
            raise HTTPException(404, f"unknown model '{model}'")
        cat, name = POST[model], model
    if not p.covers("models", group_of(name), name):
        raise HTTPException(403, f"this key may not control {name}")
    return cat, name


@router.post("/admin/load")
async def admin_load(body: AdminModel, request: Request) -> dict:
    """Start loading a model (in the background; the status shows "loading") and optionally set its idle timer.
    It goes through the scheduler like any request: it may evict others, or be refused (shown in the decision log).
    With force, it evicts nothing and loads past the ceiling; if the card runs out of memory, the load fails."""
    p = auth.require_admin(request, "models", "included")
    who = p.who
    cat, name = admin_category(body.model, p)

    async def load() -> None:
        try:
            await admit_model(cat, name, fallbacks=False, force=body.force)
            if body.ttl is not None:
                SCHED.set_timer(cat.worker_name(name), body.ttl)
                if cat.current is not None:
                    cat.current.ttl = max(0.0, body.ttl)
        except Exception as e:
            log(f"loading {name} from the {who} failed: {getattr(e, 'detail', e)}")

    asyncio.create_task(load())
    await asyncio.sleep(0.05)
    return {"loading": cat.worker_name(name)}


@router.post("/admin/unload")
async def admin_unload(body: AdminModel, request: Request) -> dict:
    p = auth.require_admin(request, "models", "included")
    cat, name = admin_category(body.model, p)
    if cat.is_loaded(name):
        await cat.unload(f"unloaded from the {p.who}")
        SCHED.log("unloaded", cat.worker_name(name), f"from the {p.who}")
    return {"unloaded": cat.worker_name(name)}


@router.post("/admin/ttl")
async def admin_ttl(body: AdminModel, request: Request) -> dict:
    """Set a model's idle timer (None = its configured ttl). It is remembered across unloads and restarts; on a loaded
    model it applies at once, keeping the idle time so far (one already run out leaves 5 minutes)."""
    p = auth.require_admin(request, "models", "included")
    cat, name = admin_category(body.model, p)
    worker = cat.worker_name(name)
    SCHED.set_timer(worker, body.ttl)
    ttl = SCHED.timers.get(worker, cat.models[worker].ttl)
    if cat.is_loaded(name) and cat.current is not None:
        cat.current.set_ttl(ttl)
        ttl = cat.current.ttl
    return {"model": worker, "ttl": ttl}


@router.post("/admin/config/reload")
def admin_config_reload(request: Request) -> dict:
    """Load config.yaml again now (it is also reloaded by itself when it changes). Returns the error if it doesn't
    load, and the settings that need a restart."""
    p = auth.require_admin(request, "models", "all")
    return reload_config(f"asked by the {p.who}")


@router.post("/admin/footprint/reset")
async def admin_footprint_reset(body: AdminModel, request: Request) -> dict:
    """Forget a model's learned VRAM/RAM size; its next load measures it again."""
    p = auth.require_admin(request, "models", "included")
    cat, name = admin_category(body.model, p)
    worker = cat.worker_name(name)
    SCHED.forget(worker)
    SCHED.log("forgot size", worker, f"from the {p.who}")
    return {"model": worker, "footprint": SCHED.footprint(worker)[0]}


# ---- VRAM reservations ------------------------------------------------------ #
class AdminReserve(BaseModel):
    name: str
    gb: float | None = None  # a fixed size; 0 lifts it. Leave it out for a dynamic reservation
    dynamic: dict[str, float] | None = None  # {"initial_gb", "headroom_gb", "settle_s", "initial_s"}, see reserve.py
    usage: dict[str, Any] | None = None  # how to measure its program: {"pids"}, {"process"} or {"url"}
    priority: str | None = None  # low / high / max, at most the key's vram level (the default)
    pid: int | None = None  # the program that uses the room: what it grows by comes out of it; it ends when that exits
    release: dict[str, Any] | None = None  # graceful: {"url"}, {"command"}, {"signal"} or {"drop": true}
    kill: dict[str, Any] | None = None  # forced: {"url"}, {"command"} or {"signal"}
    grace_s: float = 15  # how long a release may take before kill


class AdminResize(BaseModel):
    name: str
    gb: float | None = None  # fixed: the new size
    add_gb: float | None = None  # fixed: more (or, negative, less) than now
    headroom_gb: float | None = None  # dynamic
    initial_gb: float | None = None  # dynamic: starts the initial phase again


class AdminRelease(BaseModel):
    name: str
    force: bool = False  # straight to its kill method


def may_touch(p: auth.Principal, r: reserve.Reservation) -> None:
    if not auth.at_least("vram", p.level("vram"), r.level):
        raise HTTPException(403, f"the reservation {r.name} has priority {r.level}, above this key's")


@router.post("/admin/vram/reserve")
async def admin_vram_reserve(body: AdminReserve, request: Request) -> dict:
    """Reserve VRAM for a program on this machine (Sunshine's prep command, through tools/sunshine-prep.sh), or with
    gb 0 lift a reservation. 409 when Memorize can't free that much at that priority (see reserve.py)."""
    p = auth.require_admin(request, "vram", "low")
    old = RESERVE.items.get(body.name)
    if old is not None:
        may_touch(p, old)
    if body.gb is not None and body.gb <= 0:
        if old is not None:
            RESERVE.drop(body.name, f"lifted by the {p.who}")
        return {"name": body.name, "reserved": False}
    if not auth.is_local_direct(request):
        raise HTTPException(403, "VRAM is reserved for programs on this machine: call from it, not through a proxy")
    level = body.priority or p.level("vram")
    if level not in reserve.LEVELS or not auth.at_least("vram", p.level("vram"), level):
        raise HTTPException(403 if level in reserve.LEVELS else 400,
                            f"priority must be one of {', '.join(reserve.LEVELS)}, at most this key's ({p.level('vram')})")
    if (body.gb is None) == (body.dynamic is None):
        raise HTTPException(400, "give either gb (a fixed size) or dynamic (its program's use plus headroom)")
    dyn = body.dynamic or {}
    unknown = set(dyn) - {"initial_gb", "headroom_gb", "settle_s", "initial_s"}
    if unknown or any(not isinstance(v, (int, float)) or v < 0 for v in dyn.values()):
        raise HTTPException(400, "dynamic takes initial_gb, headroom_gb, settle_s and initial_s, none negative")
    if body.dynamic is not None and body.pid is None and body.usage is None:
        raise HTTPException(400, "a dynamic reservation needs its program: a pid or a usage source")
    total = (await GPU.read()).get("total")
    if total and max(body.gb or 0, dyn.get("initial_gb", 0), dyn.get("headroom_gb", 0)) * scheduler.GB > total:
        raise HTTPException(400, f"that's more than the card has ({total / scheduler.GB:.1f} GB)")
    started = None
    if body.pid is not None:
        try:
            started = psutil.Process(body.pid).create_time() if psutil is not None else None
        except psutil.Error:
            raise HTTPException(400, f"no process {body.pid}")
    usage = reserve.clean_usage(body.usage)
    release = reserve.clean_method(body.release, "release", body.pid)
    kill = reserve.clean_method(body.kill, "kill", body.pid)
    if level != "max" and not (release and kill):
        raise HTTPException(400, "below max priority, a reservation needs release and kill methods: Memorize may take "
                                 "it back for a higher-priority load")
    gb = scheduler.GB
    r = reserve.Reservation(body.name, int((body.gb or 0) * gb), level, p.key.name if p.key else None, body.pid,
                            started, usage, dynamic=body.dynamic is not None, initial=int(dyn.get("initial_gb", 0) * gb),
                            headroom=int(dyn.get("headroom_gb", 0) * gb), settle_s=float(dyn.get("settle_s", 10)),
                            initial_s=float(dyn.get("initial_s", 120)), release=release, kill=kill,
                            grace_s=max(1.0, min(120.0, body.grace_s)))
    unloaded = await reserve_vram(r)
    per = (await GPU.read()).get("per_pid") or {}
    return {"reserved": True, "unloaded": unloaded} | r.public(per, SCHED.reserve_priority[level])


@router.post("/admin/vram/resize")
async def admin_vram_resize(body: AdminResize, request: Request) -> dict:
    """Ask for more VRAM, or give some back, keeping the reservation (re-reserving under the same name starts it over).
    More is admitted at the reservation's priority or refused (409) leaving it as it was; less is freed at once."""
    p = auth.require_admin(request, "vram", "low")
    r = RESERVE.items.get(body.name)
    if r is None:
        raise HTTPException(404, f"no reservation {body.name}")
    may_touch(p, r)
    if not auth.is_local_direct(request):
        raise HTTPException(403, "VRAM is reserved for programs on this machine: call from it, not through a proxy")
    gb = scheduler.GB
    fixed, dynamic = (body.gb, body.add_gb), (body.headroom_gb, body.initial_gb)
    if r.dynamic and any(v is not None for v in fixed) or not r.dynamic and any(v is not None for v in dynamic):
        raise HTTPException(400, "a dynamic reservation changes by headroom_gb or initial_gb, a fixed one by gb or add_gb")
    if body.gb is not None and body.add_gb is not None:
        raise HTTPException(400, "give gb or add_gb, not both")
    size = None
    if not r.dynamic:
        size = int(body.gb * gb) if body.gb is not None else r.size + int((body.add_gb or 0) * gb)
        if size <= 0:
            raise HTTPException(400, 'that leaves nothing: lift the reservation instead ({"gb": 0} to /admin/vram/reserve)')
    if any(v is not None and v < 0 for v in dynamic):
        raise HTTPException(400, "headroom_gb and initial_gb can't be negative")
    unloaded = await resize_reservation(r, size=size, headroom=None if body.headroom_gb is None else int(body.headroom_gb * gb),
                                        initial=None if body.initial_gb is None else int(body.initial_gb * gb))
    per = (await GPU.read()).get("per_pid") or {}
    return {"resized": True, "unloaded": unloaded} | r.public(per, SCHED.reserve_priority[r.level])


@router.post("/admin/vram/release")
async def admin_vram_release(body: AdminRelease, request: Request) -> dict:
    """Take a reservation back, as a higher-priority load would: its release method, then after its grace time its
    kill method (force: kill straight away). Returns at once; the status shows it go."""
    p = auth.require_admin(request, "vram", "low")
    r = RESERVE.items.get(body.name)
    if r is None:
        raise HTTPException(404, f"no reservation {body.name}")
    may_touch(p, r)
    why = f"{'killed' if body.force else 'released'} from the {p.who}"
    SCHED.log("released", f"reservation {r.name}", why)
    asyncio.create_task(reclaim(r, why, force=body.force))
    return {"name": r.name, "state": "killing" if body.force else "releasing"}


class AdminSet(BaseModel):
    name: str
    active: bool


@router.post("/admin/sets")
async def admin_sets(body: AdminSet, request: Request) -> dict:
    """Pin a set (it counts as in use, so lower priorities can't evict it, and its members load now, evicting what
    they may) or release it (unpinned; its members unload unless another set in use needs them). Sets reach beyond any
    one key's models, so this needs model control "all"."""
    who = auth.require_admin(request, "models", "all").who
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
    admin: dict[str, str] | bool | None = None  # area -> level (auth.ADMIN_LEVELS); true/false = all or nothing


class KeyChange(BaseModel):
    name: str | None = None
    access: dict[str, Any] | None = None
    admin: dict[str, str] | bool | None = None
    disabled: bool | None = None
    reset_stats: bool | None = None


def may_manage(p: auth.Principal, key_id: str) -> auth.Key:
    """A key may change or delete only keys with no more access than its own (so not, say, the one it was made by)."""
    key = auth.KEYS.get(key_id)
    p.check_grant(key.access, key.admin, f"'{key.name}' has more access than this key")
    return key


@router.get("/admin/keys")
def admin_keys(request: Request) -> dict:
    """Keys and their usage (key control "read" or more), with the model catalog and the admin levels for the editor."""
    p = auth.require_admin(request, "keys", "read")
    catalog = {g: [{"name": n, "description": m.description} for n, m in group.models.items()]
               for g, group in CATEGORIES.items()}
    return {"keys": [k.public() for k in sorted(auth.KEYS.keys.values(), key=lambda k: k.created)], "models": catalog,
            "levels": auth.ADMIN_LEVELS, "access": access_of(p)}


@router.post("/admin/keys")
def admin_key_create(body: NewKey, request: Request) -> dict:
    p = auth.require_admin(request, "keys", "write")
    p.check_grant(auth.KEYS.clean_access(body.access), auth.clean_admin(body.admin),
                  "the new key would have more access than this key")
    secret, key = auth.KEYS.create(body.name, body.access, body.admin)
    log(f"API key '{key.name}' created from the {p.who}")
    return {"secret": secret, "key": key.public()}


@router.post("/admin/keys/{key_id}")
def admin_key_update(key_id: str, body: KeyChange, request: Request) -> dict:
    p = auth.require_admin(request, "keys", "write")
    may_manage(p, key_id)
    if body.access is not None or body.admin is not None:
        key = auth.KEYS.get(key_id)
        p.check_grant(key.access if body.access is None else auth.KEYS.clean_access(body.access),
                      key.admin if body.admin is None else auth.clean_admin(body.admin),
                      "the key would have more access than this key")
    return {"key": auth.KEYS.update(key_id, body.model_dump(exclude_none=True)).public()}


@router.delete("/admin/keys/{key_id}")
def admin_key_delete(key_id: str, request: Request) -> dict:
    p = auth.require_admin(request, "keys", "read")  # read + delete
    name = may_manage(p, key_id).name
    who = p.who
    auth.KEYS.delete(key_id)
    log(f"API key '{name}' deleted from the {who}")
    return {"deleted": key_id}
