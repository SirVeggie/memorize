"""Access: API keys for clients and a password login for the web UI.

API keys are created in the web UI. Each one says which groups (stt, tts, llm, embed) it may use, optionally limited to
some models, and whether it may use the admin API (what the web UI does). Only a hash of each key is stored
(state/keys.json, with its usage stats); the key itself is shown once, when it is created.

The web UI logs in with a password (state/login.json holds its scrypt hash and the open sessions). The first password
can only be set from this machine itself (a direct connection to localhost, not through the reverse proxy), or with
`python server/main.py set-password`.
"""
from __future__ import annotations

import fnmatch
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request

STATE = Path(__file__).resolve().parent.parent / "state"
GROUPS = ("stt", "tts", "llm", "embed")
LOCAL = {"127.0.0.1", "::1", "localhost"}
DAYS_KEPT = 60


def _read(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)


def digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def new_stats() -> dict[str, Any]:
    return {"requests": 0, "errors": 0, "tokens_in": 0, "tokens_out": 0, "audio_s": 0.0, "models": {}, "days": {}}


@dataclass
class Key:
    id: str
    name: str
    prefix: str  # the start of the key, to recognise it in lists
    hash: str
    created: float
    access: dict[str, list[str]] = field(default_factory=dict)  # group -> model patterns ("*" = all); missing = none
    admin: bool = False
    disabled: bool = False
    last_used: float | None = None
    last_ip: str | None = None
    stats: dict[str, Any] = field(default_factory=new_stats)

    def allows(self, group: str, model: str | None = None) -> bool:
        if self.disabled:
            return False
        patterns = self.access.get(group)
        if not patterns:
            return False
        return model is None or any(p == "*" or fnmatch.fnmatchcase(model, p) for p in patterns)

    def public(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if k != "hash"}


class KeyStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.keys: dict[str, Key] = {}
        for item in _read(path, {"keys": []}).get("keys", []):
            item["stats"] = {**new_stats(), **(item.get("stats") or {})}
            key = Key(**item)
            self.keys[key.id] = key
        self.by_hash = {k.hash: k for k in self.keys.values()}
        self.dirty = False

    def save(self) -> None:
        _write(self.path, {"keys": [asdict(k) for k in self.keys.values()]})
        self.dirty = False

    def save_if_dirty(self) -> None:
        if self.dirty:
            self.save()

    def find(self, token: str | None) -> Key | None:
        return self.by_hash.get(digest(token)) if token else None

    @staticmethod
    def clean_access(access: dict[str, Any]) -> dict[str, list[str]]:
        out = {}
        for group, models in (access or {}).items():
            if group not in GROUPS:
                raise HTTPException(400, f"unknown group '{group}'; use {', '.join(GROUPS)}")
            models = ["*"] if models in ("*", True) else [str(m) for m in models or [] if str(m).strip()]
            if models:
                out[group] = models
        return out

    def create(self, name: str, access: dict[str, Any], admin: bool = False, secret: str | None = None) -> tuple[str, Key]:
        """A new key. `secret` keeps an existing key (when importing one clients already use)."""
        secret = secret or "sk-mem-" + secrets.token_urlsafe(24)
        if digest(secret) in self.by_hash:
            raise HTTPException(409, "that key exists already")
        key = Key(id=secrets.token_hex(4), name=name.strip() or "Unnamed key", prefix=secret[:10], hash=digest(secret),
                  created=time.time(), access=self.clean_access(access), admin=bool(admin))
        self.keys[key.id] = key
        self.by_hash[key.hash] = key
        self.save()
        return secret, key

    def get(self, key_id: str) -> Key:
        if key_id not in self.keys:
            raise HTTPException(404, f"unknown key '{key_id}'")
        return self.keys[key_id]

    def update(self, key_id: str, changes: dict[str, Any]) -> Key:
        key = self.get(key_id)
        if changes.get("name") is not None:
            key.name = str(changes["name"]).strip() or key.name
        if changes.get("access") is not None:
            key.access = self.clean_access(changes["access"])
        for flag in ("admin", "disabled"):
            if changes.get(flag) is not None:
                setattr(key, flag, bool(changes[flag]))
        if changes.get("reset_stats"):
            key.stats = new_stats()
        self.save()
        return key

    def delete(self, key_id: str) -> None:
        key = self.keys.pop(self.get(key_id).id)
        self.by_hash.pop(key.hash, None)
        self.save()

    def note(self, key: Key, group: str, model: str, ok: bool, tokens_in: int = 0, tokens_out: int = 0,
             audio_s: float = 0.0) -> None:
        """One finished request on `key`: its totals, per model and per day."""
        s = key.stats
        day = time.strftime("%Y-%m-%d")
        rows = [s, s["models"].setdefault(model, {"group": group}), s["days"].setdefault(day, {})]
        for row in rows:
            row["requests"] = row.get("requests", 0) + 1
            row["errors"] = row.get("errors", 0) + (0 if ok else 1)
            row["tokens_in"] = row.get("tokens_in", 0) + tokens_in
            row["tokens_out"] = row.get("tokens_out", 0) + tokens_out
            row["audio_s"] = round(row.get("audio_s", 0.0) + audio_s, 2)
        if len(s["days"]) > DAYS_KEPT:
            for old in sorted(s["days"])[:-DAYS_KEPT]:
                del s["days"][old]
        self.dirty = True


KEYS = KeyStore(STATE / "keys.json")


# --------------------------------------------------------------------------- #
# Requests
# --------------------------------------------------------------------------- #
def bearer(header: str | None) -> str | None:
    if header and header.lower().startswith("bearer "):
        return header[7:].strip()
    return None


def client_ip(request: Request) -> str:
    """The caller's address. Through the reverse proxy (Caddy, on this machine) it's in X-Forwarded-For."""
    host = request.client.host if request.client else ""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded and host in LOCAL:
        return forwarded.split(",")[0].strip()
    return host


def is_local_direct(request: Request) -> bool:
    """Connected straight to localhost: someone on this machine, not a visitor coming in through the reverse proxy."""
    host = request.client.host if request.client else ""
    return host in LOCAL and not request.headers.get("x-forwarded-for") and not request.headers.get("cf-connecting-ip")


def token_of(request: Request, query: bool = False) -> str | None:
    token = bearer(request.headers.get("authorization")) or request.headers.get("x-api-key")
    if not token and query:  # WebSockets from browsers can't set headers
        token = request.query_params.get("token")
    return token


def check(token: str | None, group: str, model: str | None = None, ip: str | None = None) -> Key:
    """The key for `token` if it may use `group` (and `model`); else 401 (no or unknown key) or 403."""
    key = KEYS.find(token)
    if key is None:
        raise HTTPException(401, "Invalid or missing API key", headers={"WWW-Authenticate": "Bearer"})
    if not key.allows(group, model):
        what = model or group
        raise HTTPException(403, "this key is disabled" if key.disabled else f"this key may not use {what}")
    key.last_used = time.time()
    key.last_ip = ip
    KEYS.dirty = True
    return key


def require(request: Request, group: str, model: str | None = None) -> Key:
    return check(token_of(request), group, model, client_ip(request))


# --------------------------------------------------------------------------- #
# Web UI login
# --------------------------------------------------------------------------- #
COOKIE = "memorize_session"
SESSION_DAYS = 30


class Login:
    def __init__(self, path: Path) -> None:
        self.path = path
        data = _read(path, {})
        self.password: dict[str, Any] | None = data.get("password")
        self.sessions: dict[str, dict[str, Any]] = data.get("sessions") or {}
        self.failures: dict[str, list[float]] = {}

    def _save(self) -> None:
        now = time.time()
        self.sessions = {h: s for h, s in self.sessions.items() if s.get("expires", 0) > now}
        _write(self.path, {"password": self.password, "sessions": self.sessions})

    @property
    def has_password(self) -> bool:
        return bool(self.password)

    @staticmethod
    def _hash(password: str, salt: bytes) -> str:
        return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32).hex()

    def set_password(self, password: str) -> None:
        if len(password) < 8:
            raise HTTPException(400, "use at least 8 characters")
        salt = secrets.token_bytes(16)
        self.password = {"salt": salt.hex(), "hash": self._hash(password, salt)}
        self.sessions = {}  # a new password logs everyone out
        self._save()

    def verify(self, password: str) -> bool:
        if not self.password:
            return False
        return hmac.compare_digest(self._hash(password, bytes.fromhex(self.password["salt"])), self.password["hash"])

    def throttled(self, ip: str) -> bool:
        """Five wrong passwords from one address within 10 minutes lock it out for the rest of those 10 minutes."""
        recent = [t for t in self.failures.get(ip, []) if time.time() - t < 600]
        self.failures[ip] = recent
        return len(recent) >= 5

    def failed(self, ip: str) -> None:
        self.failures.setdefault(ip, []).append(time.time())

    def open_session(self, request: Request) -> str:
        token = secrets.token_urlsafe(32)
        self.sessions[digest(token)] = {"created": time.time(), "expires": time.time() + SESSION_DAYS * 86400,
                                        "ip": client_ip(request), "agent": request.headers.get("user-agent", "")[:200]}
        self._save()
        return token

    def valid(self, token: str | None) -> bool:
        s = self.sessions.get(digest(token)) if token else None
        return s is not None and s.get("expires", 0) > time.time()

    def close_session(self, token: str | None) -> None:
        if token and self.sessions.pop(digest(token), None) is not None:
            self._save()


LOGIN = Login(STATE / "login.json")


SESSION_HEADER = "x-memorize-session"


def session_of(request: Request) -> str | None:
    """The web UI's session: its X-Memorize-Session header (the page keeps the token itself, which also works where
    the browser drops the cookie, e.g. the UI shown inside another app), else the cookie."""
    return request.headers.get(SESSION_HEADER) or request.cookies.get(COOKIE)


def require_admin(request: Request) -> str:
    """The web UI (a logged-in session) or an API key with admin access. Returns who it is, for the log.
    Changes made with the session cookie must carry the X-Memorize header, which other sites can't send (CSRF)."""
    token = token_of(request)
    if token:
        key = KEYS.find(token)
        if key is None or key.disabled or not key.admin:
            raise HTTPException(401 if key is None else 403, "this key has no admin access")
        key.last_used, key.last_ip = time.time(), client_ip(request)
        return f"key {key.name}"
    if LOGIN.valid(request.headers.get(SESSION_HEADER)):  # a header other sites can't set: no CSRF check needed
        return "web UI"
    if LOGIN.valid(request.cookies.get(COOKIE)):
        if request.method not in ("GET", "HEAD") and request.headers.get("x-memorize") != "1":
            raise HTTPException(403, "missing X-Memorize header")
        return "web UI"
    raise HTTPException(401, "log in first")
