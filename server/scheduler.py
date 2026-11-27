"""Decides which models may hold GPU memory (and RAM) at the same time.

Models belong to named sets (realtime-voice, large-llm, ...) with priorities. Before a model loads, the scheduler
checks whether its footprint fits in the budget; if not, it picks loaded models to evict: idle sets first, then
lower-priority ones, never models that are in use or part of a live set. If nothing can make room, the model's
fallback (e.g. a CPU variant) is tried, then the request waits or is refused, depending on its set.

Footprints are learned: the peak VRAM and RAM each model used while loaded, kept in state/footprints.json (per system).
Until a model has been seen, a seed from config.yaml or an estimate from its files is used.

Idle timers set from the web UI are kept in state/timers.json, so a model keeps its timer across unloads and restarts.

This module only plans and keeps the books; core.py measures, loads and evicts.
"""
from __future__ import annotations

import collections
import fnmatch
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from cmdline import PLATFORM, for_platform

GB = 2**30
MAX_PRIORITY = 1_000_000  # a "max" VRAM reservation: above every set


@dataclass
class Unit:
    """A loaded model as the scheduler sees it."""
    name: str
    slot: str  # units in one slot replace each other: loading into a slot frees whatever it holds
    vram: int  # bytes, measured now
    ram: int
    inflight: int
    evict: Callable[[str], Awaitable[None]]  # takes the reason, for the log
    external: int | None = None  # a VRAM reservation (core.RESERVE) with this priority, not a model
    over: bool = False  # loaded past the ceiling (a try or a forced load): the monitor doesn't evict others for it


@dataclass
class SetConfig:
    name: str
    priority: int
    members: list[list[str]]  # each member is a list of alternatives (fnmatch patterns allowed)
    optional: set[int] = field(default_factory=set)  # member indexes marked "?": never warmed
    on_full: str = "fallback"  # fallback | wait | refuse
    wait_s: float = 60.0
    # Live sets protect their models: a stream open on one of live_triggers, or a request to one in the last
    # live_grace seconds. Triggers are patterns; None = not a live set. (A shared model like a small LLM used for
    # images shouldn't make a voice set live; its speech models should.)
    live: list[str] | None = None
    warm: list[str] | None = None  # requests for these models load the set's other members in the background
    description: str = ""
    vram_ceiling: int | None = None  # this set's models may load up to here (e.g. one big LLM alone on the card)
    try_first: bool | None = None  # None = budget.try_first

    def contains(self, model: str) -> bool:
        return any(fnmatch.fnmatchcase(model, p) for alts in self.members for p in alts)


@dataclass
class Plan:
    ok: bool
    model: str
    need_vram: int = 0
    need_ram: int = 0
    evict: list[Unit] = field(default_factory=list)
    reason: str = ""


class Scheduler:
    def __init__(self, raw: dict[str, Any], state_dir: Path) -> None:
        self.configure(raw)
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        # Per system: the same model measures differently on Windows and Linux (Windows counts CUDA's host memory as
        # the process's own), so each keeps its own figures. A file from before that is taken as this system's.
        saved = self._read("footprints.json", {})
        if not saved or set(saved) - {"windows", "linux"}:
            saved = {PLATFORM: saved}
        self.learned_all: dict[str, dict[str, dict[str, float]]] = saved
        self.learned: dict[str, dict[str, float]] = saved.setdefault(PLATFORM, {})
        saved = self._read("sets.json", {})
        self.pinned: set[str] = {n for n in saved.get("pinned", []) if n in self.sets}
        # "<set>/<member index>" -> the alternative clients asked for last, which warming then loads
        self.preferred: dict[str, str] = dict(saved.get("preferred") or {})
        self.preferred_dirty = False
        self.reserved = 0
        # model -> idle seconds before unloading (0 = never), set from the web UI; overrides the configured ttl
        self.timers: dict[str, float] = {k: float(v) for k, v in self._read("timers.json", {}).items()}
        self.peaks: dict[str, dict[str, int]] = {}  # this load's peak per loaded model
        self.last_used: dict[str, float] = {}  # monotonic, per model
        self.live_streams: dict[str, int] = collections.Counter()  # open streams per model
        self.decisions: collections.deque = collections.deque(maxlen=200)
        self.estimate: Callable[[str], tuple[int, int] | None] = lambda name: None  # set by core.py
        # (group, worker) of an STT or TTS model, else None (set by core.py). Several speech models may stay loaded,
        # but only the one used last in its group defends with its priority: the others give way first.
        self.speech_role: Callable[[str], tuple[str, str] | None] = lambda name: None
        self.latest: dict[str, str] = {}  # speech group -> the worker used last

    def configure(self, raw: dict[str, Any]) -> None:
        """The budget, sets and footprint seeds from the config; again when the config file changes."""
        b = {k: for_platform(v) for k, v in (raw.get("budget") or {}).items()}
        b = {k: v for k, v in b.items() if v is not None}
        self.vram_ceiling = int(float(b.get("vram_ceiling_gb", 19.5)) * GB)
        self.ram_reserve = int(float(b.get("ram_reserve_gb", 6)) * GB)
        # Below this much available RAM, idle models are unloaded (core.monitor), before the system starts to swap
        self.ram_low = int(float(b.get("ram_low_gb", self.ram_reserve / GB / 2)) * GB)
        self.margin = int(float(b.get("margin_gb", 0.3)) * GB)
        # A load that would evict for VRAM first tries without evicting, if its footprint fits on the card past the
        # ceiling; only when it fails (out of memory) are the evictions made and the load tried again
        self.try_first = bool(b.get("try_first", False))
        # VRAM reservations' priorities by their key's level (max outranks everything and is never taken back), and the
        # room they keep now (set by core.measure_units), which loads leave free
        levels = b.get("reserve_priority") or {}
        self.reserve_priority = {"low": int(levels.get("low", 40)), "high": int(levels.get("high", 80)), "max": MAX_PRIORITY}
        self.active_window = float(b.get("active_window", 300))
        self.live_grace = float(b.get("live_grace", 60))
        self.default_priority = int(b.get("default_priority", 30))
        self.sets: dict[str, SetConfig] = {}
        for name, s in (raw.get("sets") or {}).items():
            members, optional = [], set()
            for i, m in enumerate(s.get("members") or []):
                text = str(m).strip()
                if text.endswith("?"):
                    optional.add(i)
                    text = text[:-1]
                members.append([a.strip() for a in text.split("|") if a.strip()])
            warm, live = s.get("warm"), s.get("live")
            self.sets[name] = SetConfig(
                name=name, priority=int(s.get("priority", self.default_priority)), members=members, optional=optional,
                on_full=str(s.get("on_full", "fallback")), wait_s=float(s.get("wait_s", 60)),
                live=None if not live else (["*"] if live is True else [str(x) for x in live]),
                warm=None if not warm else (["*"] if warm is True else [str(w) for w in warm]),
                description=str(s.get("description", "")),
                vram_ceiling=int(float(c) * GB) if (c := for_platform(s.get("vram_ceiling_gb"))) else None,
                try_first=None if (t := for_platform(s.get("try_first"))) is None else bool(t))
        self.seeds: dict[str, dict[str, float]] = {k: dict(v) for k, v in (raw.get("footprints") or {}).items()}

    # ---- persistence ------------------------------------------------------- #
    def _read(self, name: str, default: Any) -> Any:
        try:
            return json.loads((self.state_dir / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return default

    def _write(self, name: str, data: Any) -> None:
        tmp = self.state_dir / (name + ".tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(self.state_dir / name)

    # ---- bookkeeping -------------------------------------------------------- #
    def log(self, action: str, model: str, reason: str = "") -> None:
        self.decisions.appendleft({"at": time.time(), "action": action, "model": model, "reason": reason})

    def touch(self, model: str) -> None:
        self.last_used[model] = time.monotonic()
        if role := self.speech_role(model):
            self.latest[role[0]] = role[1]

    def superseded(self, model: str) -> bool:
        """An STT or TTS model that another of its group was used after: it ranks as priority 0, unless a stream is
        open on it."""
        role = self.speech_role(model)
        if not role or self.latest.get(role[0], role[1]) == role[1]:
            return False
        return not any(n and self.speech_role(m) == role for m, n in self.live_streams.items())

    def stream_opened(self, model: str) -> None:
        self.live_streams[model] += 1
        self.touch(model)

    def stream_closed(self, model: str) -> None:
        self.live_streams[model] = max(0, self.live_streams[model] - 1)
        self.touch(model)

    def observe(self, model: str, vram: int | None, ram: int | None) -> None:
        """A measurement of a loaded model; its peak over the load becomes its footprint when it unloads."""
        p = self.peaks.setdefault(model, {"vram": 0, "ram": 0})
        if vram is not None:
            p["vram"] = max(p["vram"], vram)
        if ram is not None:
            p["ram"] = max(p["ram"], ram)

    def loaded(self, model: str, load_s: float) -> None:
        """load_s 0 = unknown."""
        self.peaks[model] = {"vram": 0, "ram": 0}
        if load_s > 0:
            self.learned.setdefault(model, {})["load_s"] = round(load_s, 1)
            self._write("footprints.json", self.learned_all)

    def _commit(self, model: str, p: dict[str, int]) -> bool:
        if not p or p["vram"] + p["ram"] == 0:
            return False
        entry = self.learned.setdefault(model, {})
        new = {"vram_gb": round(p["vram"] / GB, 2), "ram_gb": round(p["ram"] / GB, 2)}
        changed = any(entry.get(k) != v for k, v in new.items())
        entry.update(new)
        return changed

    def unloaded(self, model: str) -> None:
        if self._commit(model, self.peaks.pop(model, None)):
            self._write("footprints.json", self.learned_all)

    def checkpoint(self) -> None:
        """Save the peaks of models still loaded, so a restart doesn't lose them, and changed set preferences."""
        if any([self._commit(m, p) for m, p in self.peaks.items()]):
            self._write("footprints.json", self.learned_all)
        if self.preferred_dirty:
            self._save_sets()

    def forget(self, model: str) -> None:
        """Drops a learned footprint (e.g. one measured while the model leaked), so the config seed or an estimate
        applies until the next load measures it again."""
        entry = self.learned.get(model, {})
        entry.pop("vram_gb", None)
        entry.pop("ram_gb", None)
        if model in self.peaks:
            self.peaks[model] = {"vram": 0, "ram": 0}
        self._write("footprints.json", self.learned_all)

    def footprint(self, model: str) -> tuple[int, int, str]:
        """(vram, ram, source): learned from earlier loads, else the config seed, else an estimate, else 4 GB."""
        live = self.peaks.get(model)
        for source, d in (("learned", self.learned.get(model)), ("config", self.seeds.get(model))):
            if d and "vram_gb" in d:
                vram = int(float(d["vram_gb"]) * GB)
                ram = int(float(d.get("ram_gb", 1)) * GB)
                if live:
                    vram, ram = max(vram, live["vram"]), max(ram, live["ram"])
                return vram, ram, source
        est = self.estimate(model)
        if est:
            return est[0], est[1], "estimate"
        return 4 * GB, 2 * GB, "guess"

    def set_timer(self, model: str, ttl: float | None) -> None:
        """Remembers `model`'s idle timer; None goes back to its configured ttl."""
        if ttl is None:
            self.timers.pop(model, None)
        else:
            self.timers[model] = max(0.0, ttl)
        self._write("timers.json", self.timers)

    def set_pinned(self, name: str, on: bool) -> None:
        (self.pinned.add if on else self.pinned.discard)(name)
        self._save_sets()

    def _save_sets(self) -> None:
        self._write("sets.json", {"pinned": sorted(self.pinned), "preferred": self.preferred})
        self.preferred_dirty = False

    def requested(self, model: str) -> None:
        """A client asked for `model`: it becomes the alternative its set roles warm next time."""
        for s in self.sets.values():
            for i, alts in enumerate(s.members):
                if any(fnmatch.fnmatchcase(model, a) for a in alts) and self.preferred.get(f"{s.name}/{i}") != model:
                    self.preferred[f"{s.name}/{i}"] = model
                    self.preferred_dirty = True

    # ---- set activity ------------------------------------------------------- #
    def sets_of(self, model: str) -> list[SetConfig]:
        return [s for s in self.sets.values() if s.contains(model)]

    def same_role(self, a: str, b: str) -> bool:
        """a and b are alternatives for one role of a set (two voice LLMs, two big LLMs): loading one may replace the
        other, as a client of that set asked for the switch. Members of different roles work together instead."""
        return any(any(fnmatch.fnmatchcase(a, p) for p in alts) and any(fnmatch.fnmatchcase(b, p) for p in alts)
                   for s in self.sets.values() for alts in s.members)

    def _members_used(self, s: SetConfig, within: float, now: float, only: list[str] | None = None) -> bool:
        return any(s.contains(m) and now - t < within and (only is None or any(fnmatch.fnmatchcase(m, p) for p in only))
                   for m, t in self.last_used.items())

    def set_state(self, s: SetConfig, now: float | None = None) -> str:
        """live (protected), active (only a higher priority may evict), pinned, or idle."""
        now = time.monotonic() if now is None else now
        if s.live and (any(n and any(fnmatch.fnmatchcase(m, p) for p in s.live) for m, n in self.live_streams.items())
                       or self._members_used(s, self.live_grace, now, s.live)):
            return "live"
        if s.name in self.pinned:
            return "pinned"
        if self._members_used(s, self.active_window, now):
            return "active"
        return "idle"

    def rank(self, model: str, now: float) -> tuple[int, bool]:
        """(priority that defends this loaded model, protected). An idle model defends with -1, a superseded speech
        model with 0."""
        best, protected = -1, False
        if self.superseded(model):
            return (-1 if now - self.last_used.get(model, 0) >= self.active_window else 0), False
        sets = self.sets_of(model)
        for s in sets:
            state = self.set_state(s, now)
            if state == "live":
                protected = True
            if state != "idle":
                best = max(best, s.priority)
        if not sets and now - self.last_used.get(model, 0) < self.active_window:
            best = self.default_priority
        return best, protected

    def priority(self, model: str) -> int:
        sets = self.sets_of(model)
        return max((s.priority for s in sets), default=self.default_priority)

    def policy(self, model: str) -> SetConfig | None:
        """The highest-priority set of `model`, whose on_full applies to it."""
        sets = sorted(self.sets_of(model), key=lambda s: -s.priority)
        return sets[0] if sets else None

    # ---- planning ----------------------------------------------------------- #
    def ceiling(self, model: str) -> int:
        return max([s.vram_ceiling for s in self.sets_of(model) if s.vram_ceiling] or [self.vram_ceiling])

    def tries_first(self, model: str) -> bool:
        """Whether a load of `model` that would evict for VRAM tries without evicting first (its sets' try_first, the
        highest priority's first, else budget.try_first)."""
        for s in sorted(self.sets_of(model), key=lambda s: -s.priority):
            if s.try_first is not None:
                return s.try_first
        return self.try_first

    def _slot_blocked(self, model: str, slot: str, units: list[Unit], now: float, only_idle: bool) -> str | None:
        """Whatever the slot holds is replaced by the load, so the same rules as eviction apply to it, except that
        swapping within a set (one TTS for another) is always allowed: a client of that set asked for it."""
        mine = self.priority(model)
        for u in units:
            if u.slot != slot or u.name == model:
                continue
            defend, protected = self.rank(u.name, now)
            shares = any(s.contains(model) for s in self.sets_of(u.name))
            allowed = shares or (not protected and (defend == -1 or (not only_idle and defend <= mine)))
            if only_idle and (u.inflight or defend != -1):
                allowed = False
            if not allowed:
                return f"{model} would replace {u.name} in {slot}, which is in use or higher priority"
        return None

    def try_plan(self, model: str, slot: str, units: list[Unit], used_vram: int, free_ram: int,
                 total_vram: int | None) -> Plan:
        """Loading `model` past the ceiling without evicting anything (but what its slot holds): its RAM must fit, and
        its footprint must fit on the card (total_vram, without the margin), or with total_vram None not at all (a
        forced load, which fails if the card runs out)."""
        vram, ram, source = self.footprint(model)
        plan = Plan(True, model, vram, ram)
        if reason := self._slot_blocked(model, slot, units, time.monotonic(), False):
            plan.ok, plan.reason = False, reason
            return plan
        same_slot = [u for u in units if u.slot == slot and u.name != model]
        if ram > free_ram + sum(u.ram for u in same_slot):
            plan.ok, plan.reason = False, f"{model} needs {ram / GB:.1f} GB RAM, {source} size, more than is available"
        elif total_vram is not None and vram > total_vram - used_vram - self.reserved + sum(u.vram for u in same_slot):
            plan.ok, plan.reason = False, f"{model} needs {vram / GB:.1f} GB VRAM, {source} size, more than the card has free"
        return plan

    def plan(self, model: str, slot: str, units: list[Unit], used_vram: int, free_ram: int, only_idle: bool = False) -> Plan:
        """Can `model` load into `slot` now, and what has to go first? used_vram is the card's use right now (everything
        on it), free_ram the RAM available beyond the reserve. only_idle: evict only models no set is using (warm-ups)."""
        now = time.monotonic()
        vram, ram, source = self.footprint(model)
        need_v, need_r = (vram + self.margin if vram > 0 else 0), ram
        mine = self.priority(model)
        if reason := self._slot_blocked(model, slot, units, now, only_idle):
            return Plan(False, model, need_v, need_r, reason=reason)
        same_slot = [u for u in units if u.slot == slot and u.name != model]
        free_v = self.ceiling(model) - used_vram - self.reserved + sum(u.vram for u in same_slot)
        free_r = free_ram + sum(u.ram for u in same_slot)
        plan = Plan(True, model, need_v, need_r)

        def fits() -> bool:  # a model that needs no VRAM (a CPU variant) fits even when the card is over the ceiling
            return (need_v == 0 or need_v <= free_v) and need_r <= free_r

        if fits():
            return plan
        candidates = []
        blockers = []
        for u in units:
            if u.slot == slot or u.name == model:
                continue
            if u.external is not None:  # a reservation goes only to a higher priority, and after models of its rank
                if u.external < mine and not only_idle:
                    candidates.append((1, u.external, 1, 0, 0, u))
                else:
                    blockers.append(u)
                continue
            defend, protected = self.rank(u.name, now)
            replaces = self.same_role(model, u.name)  # e.g. another LLM for the same role: a switch, like a slot swap
            if u.inflight or (protected and not replaces):
                blockers.append(u)
                continue
            shares = any(s.contains(model) for s in self.sets_of(u.name))
            if only_idle and defend != -1:
                blockers.append(u)
            elif replaces or defend < mine or defend == -1 or (defend == mine and not shares):
                candidates.append((0 if replaces else 1, defend, 0, -(now - self.last_used.get(u.name, 0)),
                                   self.learned.get(u.name, {}).get("load_s", 30), u))
            else:
                blockers.append(u)
        for *_, u in sorted(candidates, key=lambda c: c[:5]):
            if fits():
                break
            plan.evict.append(u)
            free_v += u.vram
            free_r += u.ram
        if fits():
            return plan
        plan.ok = False
        who = ", ".join(sorted({f"{u.name}" for u in blockers})) or "nothing loaded by Memorize"
        short = []
        if need_v and need_v > free_v:
            short.append(f"{need_v / GB:.1f} GB VRAM ({(need_v - free_v) / GB:.1f} GB short)")
        if need_r > free_r:
            short.append(f"{need_r / GB:.1f} GB RAM ({(need_r - free_r) / GB:.1f} GB short, keeping "
                         f"{self.ram_reserve / GB:g} GB free)")
        plan.reason = (f"{model} needs {' and '.join(short)}, {source} size, even after evicting what may go. "
                       f"In use or higher priority: {who}")
        return plan

    def warm_targets(self, trigger: str) -> list[tuple[SetConfig, list[list[str]]]]:
        """Sets warmed by a request for `trigger`, with their non-optional members' alternatives: the one clients
        asked for last first, else in config order."""
        out = []
        for s in self.sets.values():
            if s.warm and any(fnmatch.fnmatchcase(trigger, w) for w in s.warm) and s.contains(trigger):
                members = []
                for i, alts in enumerate(s.members):
                    if i in s.optional:
                        continue
                    last = self.preferred.get(f"{s.name}/{i}")
                    members.append([last, *alts] if last else alts)
                out.append((s, members))
        return out
