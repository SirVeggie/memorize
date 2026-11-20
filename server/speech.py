"""Speech: the STT and TTS endpoints, and the text and audio handling behind them.

Endpoints (auth: "Authorization: Bearer <key>" with stt or tts access, or ?token= on WebSockets):
  GET  /stt/v1/models                  configured STT models
  POST /stt/v1/audio/transcriptions    OpenAI-compatible multipart upload
  WS   /stt/v1/stream                  live PCM16 streaming (see workers/stt/moonshine/server.py)
  GET  /tts/v1/models                  configured TTS models
  GET  /tts/v1/audio/voices?model=     voices of a TTS model
  POST /tts/v1/audio/speech            OpenAI-compatible JSON; "stream": true streams audio
  WS   /tts/v1/stream                  text in as it arrives (LLM tokens), audio out (see README.md)

Pick a model with "model" (form field, JSON field, or ?model= on the WebSocket).
A missing or unknown model uses the one already loaded, else the group's default.
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import re
import time
from urllib.parse import urlencode

import av
import httpx
import numpy as np
import websockets
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict

import auth
import settings
from core import (POST, SCHED, STREAMING_MODES, STT, TTS, Category, Group, ModelConfig, Worker, WorkerError,
                  admit_model, client, log, note_failure, record)
from settings import SettingError

router = APIRouter()

STT_FIELDS = ("file", "model", "response_format")  # an upload's own fields, not settings
# OpenAI's other transcription fields: models whose settings don't list them ignore them
STT_STANDARD = ("language", "prompt", "temperature", "timestamp_granularities", "timestamp_granularities[]", "stream",
                "chunking_strategy", "include", "include[]", "rate")


def check_settings(name: str, schema: dict | None, values: dict,
                   standard: tuple[str, ...] = settings.STANDARD) -> dict:
    """`values` checked against model `name`'s settings (settings.check), as a 400 naming the setting."""
    try:
        return settings.check(name, schema, values, standard)
    except SettingError as e:
        raise HTTPException(400, str(e), headers={"X-Memorize-Setting": e.setting}) from None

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
        self.sounds = {t.lower() for t in sound_tags}
        self.pattern = FREE_TAG if free_form else TAG

    @staticmethod
    def name(m: re.Match) -> str:
        return " ".join(m.group(1).split()).lower()

    def is_style(self, name: str) -> bool:
        return name in self.names or (self.free_form and name != RESET_TAG and name not in self.sounds)

    @classmethod
    def of(cls, cfg: ModelConfig, options: dict | None = None) -> "Styles":
        """The model's styles, or none when the request turns tags off (options tags=false: the model reads the
        brackets itself)."""
        if options and options.get("tags") in (False, "false", "0", 0):
            return cls()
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

    def take_rest(self) -> str | None:
        """All the text not handed out yet, in one piece (once no more is coming)."""
        self._cut(final=True)
        rest = " ".join(self.ready).strip()
        self.ready, self.raw, self.forced = [], "", False
        return rest or None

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



def settings_of(m: ModelConfig) -> dict | None:
    """The model's settings, with choices read from disk where a property asks for them: "x-choices": "loras" lists
    the <name>.lora folders in its voices folder (VoxCPM2's voice LoRAs), read on every call like the voices."""
    schema = m.settings
    props = (schema or {}).get("properties") or {}
    dynamic = [k for k, p in props.items() if p.get("x-choices") == "loras"]
    if not dynamic:
        return schema
    found = sorted(p.stem for p in m.voices_dir.glob("*.lora") if p.is_dir()) \
        if m.voices_dir is not None and m.voices_dir.is_dir() else []
    choices = [{"const": "", "title": "None"}, *({"const": n, "title": n} for n in found)]
    return {**schema, "properties": {**props, **{k: {**props[k], "oneOf": choices} for k in dynamic}}}


def model_entry(cat: Category, m: ModelConfig) -> dict:
    item = {
        "id": m.name,
        "object": "model",
        "owned_by": "local",
        "aliases": m.aliases,
        "description": m.description,
        "default": m.name == cat.default,
        "loaded": cat.is_loaded(m.name),
        "type": cat.name,  # not OpenAI's: which API serves the model (stt, tts)
        "features": m.features,
        "has_guide": m.guide is not None and m.guide.is_file(),
        "settings": settings_of(m),  # JSON Schema of what a client may set, with x- UI hints (settings.py)
        # models in one slot swap; other slots stay loaded alongside
        "slot": cat.slot_of[m.name].name if isinstance(cat, Group) else cat.name,
    }
    if cat.name == "tts":
        item["streaming"] = m.streaming
        item["tags"] = {"style": m.style_tags, "sound": m.sound_tags, "reset": RESET_TAG if m.style_tags else None}
        item["base"] = m.base  # shares this model's worker: switching between them doesn't reload
        item["post"] = m.post  # post processor the audio goes through, e.g. "lavasr"
    return item


def model_list(cat: Category, key: auth.Key) -> dict:
    """The models `key` may use."""
    return {"object": "list", "data": [model_entry(cat, m) for m in cat.models.values() if key.allows(cat.name, m.name)]}


def model_detail(cat: Category, model_id: str) -> dict:
    """One model, plus its guide: Markdown on what it supports and how to use it well."""
    name = cat.lookup.get(model_id.lower())
    if name is None:
        raise HTTPException(404, f"unknown {cat.name.upper()} model '{model_id}'; see /{cat.name}/v1/models")
    m = cat.models[name]
    item = model_entry(cat, m)
    item["guide"] = m.guide.read_text(encoding="utf-8") if item["has_guide"] else None
    return item


@router.get("/stt/v1/models")
def stt_models(request: Request) -> dict:
    return model_list(STT, auth.require(request, "stt"))


@router.get("/stt/v1/models/{model_id}")
def stt_model(model_id: str, request: Request) -> dict:
    auth.require(request, "stt", STT.lookup.get(model_id.lower(), model_id))
    return model_detail(STT, model_id)


@router.get("/tts/v1/models")
def tts_models(request: Request) -> dict:
    return model_list(TTS, auth.require(request, "tts"))


@router.get("/tts/v1/models/{model_id}")
def tts_model(model_id: str, request: Request) -> dict:
    auth.require(request, "tts", TTS.lookup.get(model_id.lower(), model_id))
    return model_detail(TTS, model_id)


# ---- STT ------------------------------------------------------------------ #
@router.post("/stt/v1/audio/transcriptions")
@router.post("/v1/audio/transcriptions")
async def transcriptions(request: Request) -> Response:
    auth.require(request, "stt")  # before reading the upload
    body = await request.body()
    form = await request.form()
    requested = form.get("model")
    fields = {k: v for k, v in form.multi_items() if isinstance(v, str) and k not in STT_FIELDS}
    await form.close()
    name = STT.resolve(requested if isinstance(requested, str) else None)
    key = auth.require(request, "stt", name)
    check_settings(name, STT.models[name].settings, fields, STT_STANDARD)
    t0 = time.monotonic()
    size = f"{len(body) / 1024:.0f} KB upload"
    async with STT.use(name) as w:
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
            record(w.name, "transcribe", False, t0, ready, size=size, error=detail, key=key)
            raise HTTPException(502, f"{w.name} failed: {detail}") from e
        if r.status_code >= 500:
            await note_failure(w, r.text)
    audio = None
    with contextlib.suppress(Exception):
        audio = float(r.json()["duration"])  # verbose_json only
    record(w.name, "transcribe", r.status_code < 400, t0, ready, audio_s=audio, size=size,
           error=None if r.status_code < 400 else r.text, key=key)
    return Response(r.content, status_code=r.status_code, media_type=r.headers.get("content-type"),
                    headers={"X-Model": w.name})


@router.websocket("/stt/v1/stream")
@router.websocket("/v1/audio/transcriptions/stream")
@router.websocket("/stt/v1/audio/transcriptions/stream")  # next to the POST, under either base
async def stt_stream(ws: WebSocket) -> None:
    try:
        name = STT.resolve(ws.query_params.get("model"))
        key = auth.check(auth.token_of(ws, query=True), "stt", name, auth.client_ip(ws),
                         auth.session_token(ws, query=True))
    except HTTPException as e:
        await ws.close(code=4401 if e.status_code == 401 else 4403, reason=str(e.detail)[:120])
        return
    params = {k: v for k, v in ws.query_params.items() if k not in ("token", "model")}
    try:
        settings.check(name, STT.models[name].settings, params, STT_STANDARD)
    except settings.SettingError as e:
        await ws.close(code=4400, reason=str(e)[:120])
        return
    sent = 0  # audio bytes passed on, for the stats
    try:
        async with STT.use(name) as w:
            t0 = time.monotonic()
            url = f"ws://127.0.0.1:{w.port}/v1/stream" + (f"?{urlencode(params)}" if params else "")
            async with contextlib.AsyncExitStack() as done:
                SCHED.stream_opened(w.name)  # a live conversation: its set's models are protected while it lasts
                done.callback(SCHED.stream_closed, w.name)
                done.callback(lambda: record(w.name, "live stream", True, t0,
                                             audio_s=sent / 2 / float(params.get("rate") or 16000), key=key))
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
    post: str | None = None  # post processing (check_post): None = the model's own, "none", "lavasr", "lavasr:rebuild", ...


@router.get("/tts/v1/audio/voices")
@router.get("/v1/audio/voices")
async def voices(request: Request, model: str | None = None) -> Response:
    """Voices of a model, from config.yaml, so asking does not load the model.
    No model = the loaded model (else the default). An unknown model name is a 404."""
    auth.require(request, "tts")
    model = split_model(model)[0]
    if model:
        name = TTS.lookup.get(model.lower())
        if name is None:
            raise HTTPException(404, f"unknown TTS model '{model}'; see /tts/v1/models")
    else:
        name = TTS.resolve(None)
    auth.require(request, "tts", name)
    cfg = TTS.models[name]
    if cfg.voices is None and cfg.voices_dir is None:
        async with TTS.use(name) as w:  # no static list: ask the worker (loads it)
            r = await client.get(w.base + "/voices")
        return Response(r.content, status_code=r.status_code, media_type="application/json", headers={"X-Model": name})
    names = list(cfg.voices or [])
    if cfg.voices_dir is not None and cfg.voices_dir.is_dir():
        names += [p.stem for p in sorted(cfg.voices_dir.glob("*.wav")) if p.stem not in names]
    default = cfg.default_voice if cfg.default_voice in names else (names[0] if names else None)
    return JSONResponse({"voices": names, "default": default}, headers={"X-Model": name})


# A request's `post` setting: none, a post processor (lavasr), or one with a mode (lavasr:rebuild, lavasr:denoise).
# lavasr upsamples models under 44.1 kHz and passes the rest through; rebuild makes LavaSR regenerate everything above
# 8 kHz from 16 kHz audio, for any model (a clean-up pass); denoise also runs its denoiser first.
POST_MODES = {"": "", "rebuild": "&mode=rebuild", "denoise": "&mode=rebuild&denoise=1"}


def check_post(value: str | None) -> None:
    """Raises SettingError for a `post` value that isn't none, a post processor or one with a known mode."""
    if value in (None, "", "none"):
        return
    name, _, mode = value.partition(":")
    if name not in POST or mode not in POST_MODES:
        choices = ", ".join(f"{p}{':' + m if m else ''}" for p in POST for m in POST_MODES)
        raise SettingError("post", f"post must be none or one of {choices}, not '{value}'")


# The same choice as a model-name suffix, for clients that can only pick a model (e.g. Scribe's scribe.audio.speak):
# "voxcpm2+rebuild" is voxcpm2 with post "lavasr:rebuild". Model settings ride along the same way as name=value
# suffixes: "voxcpm2+rebuild+lora=shadowheart-900+transcript=off". They override the request's own values and are
# checked like them.
POST_SUFFIXES = {"none": "none", "lavasr": "lavasr", "upsample": "lavasr", "rebuild": "lavasr:rebuild",
                 "denoise": "lavasr:denoise"}
SETTING_SUFFIX = re.compile(r"([A-Za-z_]\w*)=(.*)")


def split_model(model: str | None) -> tuple[str | None, str | None, dict[str, str]]:
    """"voxcpm2+rebuild+lora=x" -> ("voxcpm2", "lavasr:rebuild", {"lora": "x"}); suffixes are read from the end up
    to the first one that is neither a post choice nor name=value, so other names with a "+" are left as they are."""
    post, options = None, {}
    while model and "+" in model:
        base, _, suffix = model.rpartition("+")
        if suffix.lower() in POST_SUFFIXES and post is None:
            post = POST_SUFFIXES[suffix.lower()]
        elif m := SETTING_SUFFIX.fullmatch(suffix):
            options.setdefault(m.group(1), m.group(2))
        else:
            break
        model = base
    return model or None, post, options


def post_of(model_post: str | None, requested: str | None) -> str | None:
    """The post processing to run: the request's choice ("none" for none), else the model's own (-clean variants)."""
    if requested in (None, ""):
        return model_post
    return None if requested == "none" else requested


async def post_process(name: str, source, rate: int, stack: contextlib.AsyncExitStack):
    """Run streamed int16 PCM through post processor `name` (a worker with WS /process; "lavasr:rebuild" picks a
    mode). Returns the processed stream and its sample rate. The worker stays loaded next to the TTS model."""
    name, _, mode = name.partition(":")
    if not POST[name].is_loaded(name):
        await admit_model(POST[name], name, fallbacks=False)
    worker = await stack.enter_async_context(POST[name].use(name))
    ws = await stack.enter_async_context(
        websockets.connect(f"ws://127.0.0.1:{worker.port}/process?rate={rate}{POST_MODES[mode]}", max_size=None))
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


@router.post("/tts/v1/audio/speech")
@router.post("/v1/audio/speech")
async def speech(req: SpeechRequest, request: Request) -> Response:
    auth.require(request, "tts")
    fmt = req.response_format.lower()
    if fmt not in MEDIA_TYPES:
        raise HTTPException(400, f"response_format must be one of {', '.join(MEDIA_TYPES)}")
    if not req.input.strip():
        raise HTTPException(400, "input is empty")
    req.model, suffix, model_options = split_model(req.model)
    req.post = req.post or suffix
    try:
        check_post(req.post)
    except SettingError as e:
        raise HTTPException(400, str(e)) from None

    t0 = time.monotonic()
    name = TTS.resolve(req.model)
    key = auth.require(request, "tts", name)
    cfg = TTS.models[name]  # the requested model or variant; its worker may be the base's
    given = dict(req.model_extra or {})
    for f in settings.STANDARD:
        if f in req.model_fields_set:
            given[f] = getattr(req, f)
    options = check_settings(name, settings_of(cfg), {**given, **model_options})
    chunks = carry_styles(CHUNKERS[cfg.streaming](req.input), Styles.of(cfg, options), cfg.split_at_styles)
    if not chunks:  # e.g. the input was only "[normal]"
        raise HTTPException(400, "input is empty")
    payload = {"chunks": chunks, "voice": req.voice, "speed": options.pop("speed", req.speed),
               "instructions": options.pop("instructions", req.instructions), "options": options}

    stack = contextlib.AsyncExitStack()
    w: Worker | None = None
    size = f"{len(req.input)} chars"
    try:
        w = await stack.enter_async_context(TTS.use(name))
        upstream = await client.send(client.build_request("POST", w.base + "/synthesize", json=payload), stream=True)
        stack.push_async_callback(upstream.aclose)
        if upstream.status_code != 200:
            detail = (await upstream.aread()).decode("utf-8", "replace")
            if upstream.status_code >= 500:
                await note_failure(w, detail)
            raise HTTPException(upstream.status_code, detail)
        rate = int(upstream.headers.get("x-sample-rate", "24000"))
        source = upstream.aiter_bytes()
        post = post_of(cfg.post, req.post)
        if post:
            source, rate = await post_process(post, source, rate, stack)
    except BaseException as e:
        await stack.aclose()
        if isinstance(e, Exception):
            if w is not None and isinstance(e, httpx.HTTPError):
                await note_failure(w, f"{type(e).__name__}: {e}")
            record(name, "speech", False, t0, size=size, key=key,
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
            record(name, "speech", False, t0, ready, size=size, error=f"{type(e).__name__}: {e}", key=key)
            raise
        finally:
            await stack.aclose()
        data = await asyncio.to_thread(encode_all, fmt, rate, pcm[: len(pcm) // 2 * 2])
        log(f"speech {name}: done in {time.monotonic() - t0:.1f}s, {len(pcm) / 2 / rate:.1f}s audio")
        record(name, "speech", True, t0, ready, audio_s=len(pcm) / 2 / rate, first_at=first_at, size=size, key=key)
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
                   audio_s=samples / rate, first_at=first_at, size=size, key=key,
                   error=outcome if outcome.startswith("failed") else None)

    return StreamingResponse(body(), media_type=MEDIA_TYPES[fmt], headers=headers)


# ---- TTS input streaming --------------------------------------------------- #
# WS /tts/v1/stream: the client sends text as it arrives (e.g. LLM tokens) and gets audio back while
# it is still sending. The gateway decides where to cut the text for each model. One connection can
# carry many turns (replies); each turn is a separate audio stream. Messages are described in README.md.
SETTINGS = ("model", "voice", "speed", "response_format", "instructions", "post")


class Turn:
    def __init__(self, n: int, settings: dict, key: auth.Key) -> None:
        self.n = n
        self.key = key
        self.settings = {**settings, "options": dict(settings["options"])}
        self.model: str | None = None
        with contextlib.suppress(HTTPException):  # no TTS models: run_turn reports it
            self.model = TTS.resolve(settings["model"])
        self.text = TextStream(Styles.of(TTS.models[self.model], self.settings["options"]) if self.model else Styles())
        self.wake = asyncio.Event()
        self.ended = False  # the client sent "end": no more text for this turn
        self.finished = False  # "done" was sent
        self.task: asyncio.Task | None = None


def apply_settings(settings: dict, data: dict) -> dict | None:
    """Update settings from a config message or query parameters. Returns an error message, if any (then nothing
    changes). Model options are checked against the model's settings; when the message switches models, options
    carried over from earlier messages that the new model doesn't take are dropped (the config echo shows what's left)."""
    new = {**settings, "options": dict(settings["options"])}
    model_options: dict[str, str] = {}
    for key, value in data.items():
        if key in ("type", "token"):
            continue
        if key == "speed":
            try:
                new["speed"] = float(value)
            except (TypeError, ValueError):
                return {"message": "speed must be a number", "setting": "speed"}
        elif key == "response_format":
            if str(value).lower() not in MEDIA_TYPES:
                return {"message": f"response_format must be one of {', '.join(MEDIA_TYPES)}", "setting": "response_format"}
            new["response_format"] = str(value).lower()
        elif key == "model":
            new["model"], suffix, model_options = split_model(None if value in (None, "") else str(value))
            if suffix:
                new["post"] = suffix
        elif key == "post":
            try:
                check_post(None if value in (None, "") else str(value))
            except SettingError as e:
                return {"message": str(e), "setting": "post"}
            new["post"] = None if value in (None, "") else str(value)
        elif key in SETTINGS:
            new[key] = None if value in (None, "") else str(value)
        elif key == "options" and isinstance(value, dict):
            new["options"].update(value)
        else:
            new["options"][key] = value  # model options such as temperature, like extra fields on /speech
    new["options"].update(model_options)
    try:
        name = TTS.resolve(new["model"])
    except HTTPException:
        name = None
    if name is not None:
        schema = TTS.models[name].settings
        if schema and "model" in data and new["model"] != settings["model"]:
            props = schema.get("properties") or {}
            given = set(data) | set(data.get("options") or {}) | set(model_options)
            new["options"] = {k: v for k, v in new["options"].items() if k in props or k in given}
        try:
            stream_options(name, new)
        except SettingError as e:
            return {"message": str(e), "setting": e.setting}
    settings.clear()
    settings.update(new)
    return None


def stream_options(name: str, s: dict) -> dict:
    """A stream's speed, instructions and options for `name`, checked against its settings."""
    given = {**s["options"], "speed": s["speed"]}
    if s["instructions"] is not None:
        given["instructions"] = s["instructions"]
    return settings.check(name, settings_of(TTS.models[name]), given)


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
        if not turn.key.allows("tts", name):
            raise PermissionError(f"this key may not use {name}")
        cfg = TTS.models[name]
        tag_styles = Styles.of(cfg, s["options"])
        styles = StyleCarry(tag_styles)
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
                    pieces.extend(split_styles(chunk, tag_styles if cfg.split_at_styles else Styles()))
                    continue
                if turn.ended:
                    return None
                await turn.wake.wait()

        async def next_request() -> list[str] | None:
            """The chunks for the next /synthesize request. A model that streams natively gets all the text left in
            one request once the turn's text is complete, as /audio/speech does: it speaks it as one continuous take
            (carrying on across its own style tags), instead of starting over from the voice at each chunk."""
            if cfg.streaming == "native" and turn.ended:
                rest = turn.text.take_rest()
                found = pieces + split_styles(rest, tag_styles if cfg.split_at_styles else Styles()) if rest \
                    else list(pieces)
                pieces.clear()
                chunks = [c for c in map(styles.apply, found) if c]
                return chunks or None
            chunk = await next_chunk()
            return [chunk] if chunk else None

        chunks = await next_request()
        if chunks is None:  # the turn had no speakable text
            await ws.send_json({"type": "done", "turn": turn.n})
            turn.finished = True
            return
        options = stream_options(name, s)  # the model may differ from the one the config was checked for
        payload = {"voice": s["voice"], "speed": options.pop("speed", s["speed"]),
                   "instructions": options.pop("instructions", s["instructions"]), "options": options}
        async with contextlib.AsyncExitStack() as stack:
            w = await stack.enter_async_context(TTS.use(name))

            spoken = ""  # the previous chunk's text, so a worker can put the right pause before the next one

            async def synth(texts: list[str]) -> httpx.Response:
                nonlocal spoken, chars
                options = {**payload["options"], "after": spoken[-200:]} if spoken else payload["options"]
                r = await client.send(client.build_request(
                    "POST", w.base + "/synthesize", json={**payload, "options": options, "chunks": texts}), stream=True)
                spoken = texts[-1]
                chars += sum(map(len, texts))
                if r.status_code != 200:
                    detail = (await r.aread()).decode("utf-8", "replace")
                    await r.aclose()
                    if r.status_code >= 500:
                        await note_failure(w, detail)
                    raise WorkerError(f"{name} failed ({r.status_code}): {detail[:300]}")
                return r

            ready = time.monotonic()
            first = await synth(chunks)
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
                    texts = await next_request()  # waits for more text if the client is still sending
                    r = await synth(texts) if texts else None

            src = source()
            post = post_of(cfg.post, s.get("post"))
            if post:
                src, rate = await post_process(post, src, rate, stack)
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
        record(name, "ws turn", True, t0, ready, audio_s=samples / rate, first_at=first_at, size=f"{chars} chars",
               key=turn.key)
    except asyncio.CancelledError:
        log(f"stream turn {turn.n}: cancelled after {time.monotonic() - t0:.1f}s")
        raise
    except Exception as e:
        message = str(e.detail) if isinstance(e, HTTPException) else str(e) or type(e).__name__
        log(f"tts stream turn {turn.n}: {message}")
        if w is not None and isinstance(e, httpx.HTTPError):
            await note_failure(w, f"{type(e).__name__}: {e}")
        if name and not isinstance(e, PermissionError):
            record(name, "ws turn", False, t0, ready, audio_s=samples / rate, size=f"{chars} chars",
                   error=message, key=turn.key)
        with contextlib.suppress(Exception):
            extra = {"setting": e.setting} if isinstance(e, SettingError) else {}
            await ws.send_json({"type": "error", "turn": turn.n, "message": message, **extra})
            await ws.send_json({"type": "done", "turn": turn.n, "error": True})
    turn.finished = True


@router.websocket("/tts/v1/stream")
@router.websocket("/v1/audio/speech/stream")
@router.websocket("/tts/v1/audio/speech/stream")
async def tts_stream(ws: WebSocket) -> None:
    try:
        key = auth.check(auth.token_of(ws, query=True), "tts", None, auth.client_ip(ws),
                         auth.session_token(ws, query=True))
    except HTTPException as e:
        await ws.close(code=4401 if e.status_code == 401 else 4403, reason=str(e.detail)[:120])
        return
    settings: dict = {"model": None, "voice": None, "speed": 1.0, "response_format": "mp3",
                      "instructions": None, "post": None, "options": {}}
    await ws.accept()
    error = apply_settings(settings, dict(ws.query_params))
    if error:
        await ws.send_json({"type": "error", **error})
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
                await ws.send_json({"type": "error", **error} if error else
                                   {"type": "config", **{k: settings[k] for k in SETTINGS}, "options": settings["options"]})
            elif kind == "text":
                if current is None:
                    count += 1
                    current = Turn(count, settings, key)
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

