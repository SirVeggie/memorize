"""Speech to speech: one WebSocket that hears the user and answers aloud, running STT, an LLM and TTS inside Memorize
so a client makes no round trips of its own: WS /v1/audio/conversation (also /s2s/v1/conversation).

The client streams its microphone (PCM16 mono) and plays the audio that comes back (PCM16 mono at `out_rate`). Which
models do the work is a setting (stt, llm, tts and their options), so cheaper or faster ones can be swapped in.

What happens to a turn, and where it saves time:
  end of speech   a voice activity detector finds speech; a turn ends after `end_ms` of silence when its transcript
                  ends a sentence, after `end_ms_long` when it trails off ("and...", no closing punctuation)
  partials        while the user talks, the utterance is transcribed again every `partial_ms` (shown to the client)
  speculation     at a pause of `speculate_ms`, the utterance is transcribed and a reply starts (LLM and TTS) with
                  its audio held back. If the pause turns out to end the turn and the transcript means the same
                  (hesitations like "um" aside), that audio plays at once; if the user said more, it's thrown away
  streaming       the TTS speaks the reply while the LLM writes it, cut where Memorize's TTS stream cuts (the first
                  piece may end at a clause), with the TTS model's own streaming mode and style tags
  fillers         short phrases ("Hmm.", "Okay.") rendered in the session's voice when it opens; when a reply's first
                  audio isn't there within `filler_wait_ms` of the end of the turn, one that fits the turn (a
                  question or a statement) plays while it comes
  backchannels    optionally "Mm-hm." in a long pause while the user is still talking
  barge-in        the reply plays on while the user talks over it, and stops (`clear`: the client drops its audio)
                  only once a transcript of what they said is a real interruption: two words that aren't "yeah",
                  "mm-hm" or the like, or a word like "stop" or "wait". The reply stays in the history only as far as
                  it was heard
A conversation outlives its connection: a client that sends the same `conversation` id again goes on with it.
Every turn reports its timings, measured from the end of the user's speech. Messages are described in README.md.
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
import io
import json
import random
import re
import time
import wave
from typing import Any, AsyncIterator, Awaitable, Callable

import av
import numpy as np
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

import auth
import settings
import speech
from core import LLM, RAW_CONFIG, SCHED, STT, TTS, WorkerError, client, log, note_activity, note_failure, record
from settings import SettingError

router = APIRouter()

RATE = 16000  # what the VAD and the STT get
FRAME = RATE // 50  # 20 ms
FRAME_MS = 20

_cfg = RAW_CONFIG.get("converse") or {}
INSTRUCTIONS = str(_cfg.get("instructions") or """You are the voice in a spoken conversation. Everything you write is \
read aloud by text-to-speech, and you hear the user through speech recognition, so expect recognition mistakes and \
guess what they meant.
- Write plain spoken sentences: no markdown, lists, emoji, code or URLs.
- Keep it short, usually one to three sentences, unless asked for more. Start with the most useful sentence.
- If the user's words were only a hesitation or noise, or clearly unfinished, reply exactly <silent>.""").strip()
# Told to the LLM when `expressive` is on: the TTS model's own tags, or (free-form models) how to write one
EXPRESSIVE = ("You can set the tone of voice: start a sentence with one of these tags in square brackets: {tags}. "
              "It lasts until another tag, or [normal]. Use them sparingly, where the feeling changes.")
EXPRESSIVE_SOUNDS = "You can also make a sound where it happens in a sentence, with one of these tags: {tags}."
EXPRESSIVE_FREE = (
    "You can set the tone of voice: start a sentence with a tag in square brackets, a few words that describe how "
    "it's said (emotion, pace, energy), such as [happy], [whispering], [warm, teasing, a little smug] or "
    "[tired, speaking slowly]. Describe the delivery, not the speaker (no gender or age). A tag isn't a sound: "
    "write [laughing], not [laugh]. It lasts until another tag, or [normal]. Use tags sparingly, where the feeling "
    "changes.")

# Every setting a client may send (query parameters or a config message), with its default; config.yaml's converse:
# defaults: overrides these.
DEFAULTS: dict[str, Any] = {
    "stt": None, "llm": None, "tts": None,  # None: converse.<type> in config.yaml, else the group's default
    "voice": None, "speed": 1.0, "instructions": None,  # TTS voice, speed and (VoxCPM2) voice description
    "tts_options": {}, "stt_options": {}, "llm_options": {},
    # Post processing for the TTS audio (speech.check_post): "lavasr" upsamples models under 44.1 kHz, "lavasr:rebuild"
    # regenerates the top end of any model's audio, "lavasr:denoise" also denoises; None: the model's own (the -clean
    # variants have one), "none": none
    "post": None,
    "system": None,  # the LLM's instructions; None = INSTRUCTIONS
    "expressive": False,  # tell the LLM about the TTS model's style tags
    "rate": RATE,  # sample rate of the microphone audio the client sends
    "out_rate": 24000,  # sample rate of the audio sent back
    "language": None,  # the language spoken (ISO code or name), a hint for the STT model; None detects it
    "vad_db": 10.0,  # speech: this many dB over the noise floor
    # Loudness gate: once the user's speech level is known from their answered turns, sounds more than gate_db
    # under it aren't speech (a TV, a voice across the room). speech_db seeds it, e.g. from an earlier session.
    "gate": True, "gate_db": 18.0, "speech_db": None,
    "end_ms": 600, "end_ms_long": 1200,
    # An utterance needs this much continuous sound (a 20 ms dip allowed): a knock or a bump is shorter, while even
    # "yeah" is one unbroken sound. Shorter ones are dropped before they're transcribed.
    "min_sound_ms": 250,
    "speculate": True, "speculate_ms": 240,
    "partials": True, "partial_ms": 700,
    "early_clause": True,  # the first TTS piece may end at a clause instead of a sentence
    "barge_in": True, "barge_ms": 300,
    "deaf": False,  # ignore the microphone while speaking (no echo cancellation, no headphones)
    "fillers": True, "filler_wait_ms": 300,
    "filler_gap_ms": 600,  # silence between a filler and the reply after it, as a person would pause
    "filler_phrases": {"question": ["Hmm.", "Let me think.", "Good question."],
                       "statement": ["Mm.", "Okay.", "Right.", "I see."]},
    "backchannel": False, "backchannel_ms": 460,
    "backchannel_phrases": ["Mm-hm.", "Mm.", "Yeah."],
    "max_history": 40,  # messages kept for the LLM
}
for _k, _v in (_cfg.get("defaults") or {}).items():
    if _k in DEFAULTS:
        DEFAULTS[_k] = _v
MODEL_DEFAULTS = {t: _cfg.get(t) for t in ("stt", "llm", "tts")}

# Words that carry no meaning of their own: a transcript that changed only by these still fits a speculative reply.
HESITATIONS = {"um", "uh", "umm", "uhh", "erm", "er", "hmm", "hm", "mm", "mmm", "ah", "eh",
               "嗯", "嗯嗯", "啊", "呃", "额", "哦", "唔", "えー", "あの"}  # what a multilingual STT makes of a murmur
# An utterance over a reply made only of these isn't a turn: the reply plays on.
ACK_WORDS = HESITATIONS | {"mm-hm", "mhm", "uh-huh", "yeah", "yes", "yep", "right", "okay", "ok", "sure", "i", "see",
                           "go", "on", "got", "it", "alright", "cool", "nice", "wow", "oh"}
# Any of these over a reply stops it, though it's one word.
STOP_WORDS = {"stop", "wait", "hold", "hang", "pause", "quiet", "enough", "shush"}
# A turn ending with one of these is probably unfinished.
CONTINUES = {"and", "but", "so", "because", "or", "like", "the", "a", "an", "to", "of", "with", "if", "that", "which",
             "then", "my", "your", "is", "are", "was", "for", "in", "on", "at", "when", "while", "about", "um", "uh"}
QUESTION_START = re.compile(r"^\s*(what|why|how|who|whose|where|when|which|can|could|would|will|should|do|does|did|"
                            r"is|are|was|were|have|has|tell me|explain)\b", re.IGNORECASE)
CLAUSE = re.compile(r"[,;:—–]\s+")
MARKDOWN = re.compile(r"[*_#`]+")


def words(text: str) -> list[str]:
    return re.findall(r"[\w'-]+", text.lower())


def meaning(text: str) -> list[str]:
    """A transcript's words without hesitations: transcripts with the same meaning() fit the same reply."""
    return [w for w in words(text) if w not in HESITATIONS]


def only_ack(text: str) -> bool:
    w = words(text)
    return bool(w) and len(w) <= 4 and all(x in ACK_WORDS for x in w)


def stops(text: str) -> bool:
    """Is this, said over a reply, a real interruption? Two words of substance, or a word like "stop"."""
    w = words(text)
    return len([x for x in w if x not in ACK_WORDS]) >= 2 or any(x in STOP_WORDS for x in w)


def finished(text: str) -> bool:
    """Does the transcript sound like a finished turn? (the closing punctuation the STT model put in, and the last word)"""
    w = words(text)
    return bool(w) and text.rstrip().endswith((".", "?", "!", "…")) and w[-1] not in CONTINUES


def is_question(text: str) -> bool:
    return text.rstrip().endswith("?") or bool(QUESTION_START.match(text))


def wav_bytes(x: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


class Resampler:
    """int16 mono PCM from one rate to another (libswresample through PyAV), keeping its state across pieces."""

    def __init__(self, src: int, dst: int) -> None:
        self.src, self.dst = src, dst
        self.r = av.AudioResampler(format="s16", layout="mono", rate=dst) if src != dst else None
        self.pts = 0
        self.rest = b""

    def __call__(self, data: bytes) -> bytes:
        data = self.rest + data
        cut = len(data) // 2 * 2
        data, self.rest = data[:cut], data[cut:]
        if self.r is None or not data:
            return data
        pcm = np.frombuffer(data, dtype="<i2")
        frame = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate, frame.pts = self.src, self.pts
        self.pts += len(pcm)
        return b"".join(f.to_ndarray().tobytes() for f in self.r.resample(frame))

    def flush(self) -> bytes:
        return b"".join(f.to_ndarray().tobytes() for f in self.r.resample(None)) if self.r is not None else b""


class EnergyVad:
    """Speech by loudness: a frame is speech when it's `margin` dB over the noise floor (the 10th percentile of the
    last 3 s, which the gaps between words keep at the noise level). Good with a headset or an echo-cancelled mic."""

    def __init__(self, margin: float) -> None:
        self.margin = margin
        self.levels: collections.deque = collections.deque([-60.0] * 50, maxlen=150)
        self.n = 0
        self.floor = -60.0
        self.gate = -100.0  # the loudness gate: quieter frames aren't speech
        self.db = -100.0  # the last frame's level

    def __call__(self, frame: np.ndarray) -> bool:
        db = self.db = 10 * np.log10(float(np.mean(frame ** 2)) + 1e-10)
        self.levels.append(db)
        self.n += 1
        if self.n % 10 == 0:
            self.floor = min(float(np.percentile(self.levels, 10)), -30.0)
        return db > max(self.floor + self.margin, -55.0, self.gate)


# Fillers and backchannels, rendered once per voice: clip_key() -> PCM at out_rate
CLIPS: dict[tuple, bytes] = {}
# Conversations kept between connections, so a client that stops talking (or reloads) and connects again with the same
# `conversation` id goes on with it: (key id, conversation id) -> {"history", "turn", "closed"}. Dropped KEEP_S after
# their last connection closed.
KEPT: dict[tuple[str, str], dict[str, Any]] = {}
KEEP_S = 12 * 3600


def kept(key: auth.Key, conversation: str | None) -> dict[str, Any]:
    now = time.time()
    for k in [k for k, c in KEPT.items() if c["closed"] and now - c["closed"] > KEEP_S]:
        del KEPT[k]
    if not conversation:
        return {"history": [], "turn": 0, "closed": None}
    c = KEPT.setdefault((key.id, conversation[:64]), {"history": [], "turn": 0, "closed": None})
    c["closed"] = None
    return c


class Reply:
    """One answer: the LLM writes it and the TTS speaks it as it comes, into `audio` (out_rate PCM, then None).
    A speculative reply runs the same way, but its audio waits there until the turn is confirmed or it's dropped."""

    def __init__(self, s: "Session", n: int, messages: list[dict], speculative: bool = False, user: str = "") -> None:
        self.s, self.n, self.user = s, n, user
        self.speculative = speculative
        self.entry: dict | None = None  # its message in the history, once spoken
        self.audio: asyncio.Queue = asyncio.Queue()
        self.text = ""  # what the LLM wrote, as spoken (no control word, no markdown)
        self.pieces: list[tuple[str, float, float]] = []  # (text, start s, end s) of this reply's audio
        self.audio_s = 0.0
        self.play_start: float | None = None  # when the client started playing it (estimated)
        self.first_audio = asyncio.Event()
        self.done = asyncio.Event()
        self.silent = False  # the LLM chose to say nothing
        self.error: str | None = None
        self.marks: dict[str, float] = {"start": time.monotonic()}
        self.stream = speech.TextStream(speech.Styles.of(TTS.models[s.tts], s.cfg["tts_options"]))
        self.wake = asyncio.Event()
        self.llm_done = False
        self.task = asyncio.create_task(self.run(messages))

    async def run(self, messages: list[dict]) -> None:
        tasks: list[asyncio.Task] = []
        try:
            tasks = [asyncio.create_task(self.think(messages)), asyncio.create_task(self.speak())]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
            for t in done:
                if t.exception() is not None:
                    raise t.exception()
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            self.error = str(e.detail) if isinstance(e, HTTPException) else str(e) or type(e).__name__
            log(f"conversation reply {self.n}: {self.error}")
        finally:
            for t in tasks:
                t.cancel()
            self.llm_done = True
            self.audio.put_nowait(None)
            self.first_audio.set()
            self.done.set()

    async def think(self, messages: list[dict]) -> None:
        """The LLM's reply, into the TTS text stream. A reply that starts with <silent> says nothing."""
        held = ""
        decided = False
        try:
            async for delta in self.s.llm_stream(messages):
                self.marks.setdefault("llm", time.monotonic())
                if not decided:
                    held += delta
                    t = held.lstrip()
                    if t.startswith("<") and ">" not in t and len(t) < 16:
                        continue  # a control word may be coming
                    if re.match(r"<\s*silent\s*>", t, re.IGNORECASE):
                        self.silent = True
                        return
                    if not t:
                        continue
                    decided, delta = True, t
                clean = MARKDOWN.sub("", delta)
                self.text += clean
                self.stream.push(clean)
                if not self.speculative:
                    await self.s.send({"type": "reply", "turn": self.n, "delta": clean})
                self.wake.set()
        finally:
            self.llm_done = True
            self.wake.set()

    async def next_chunk(self) -> str | None:
        while True:
            self.wake.clear()
            chunk = self.stream.take(final=self.llm_done)
            if chunk is not None:
                self.marks.setdefault("chunk", time.monotonic())  # the first text the TTS gets
                return chunk
            if self.llm_done:
                return None
            if self.stream.count == 0 and self.s.cfg["early_clause"]:
                # The first piece may end at a clause ("Sure, that works,"): the voice starts before the sentence ends.
                raw = self.stream.raw
                m = next((m for m in CLAUSE.finditer(raw) if len(raw[:m.start()].split()) >= 4), None)
                if m is not None:
                    chunk, self.stream.raw = raw[:m.end()].strip(), raw[m.end():]
                    self.stream.count += 1
                    self.marks.setdefault("chunk", time.monotonic())
                    return chunk
            await self.wake.wait()

    async def speak(self) -> None:
        def sink(pcm: bytes) -> None:
            if pcm:
                self.audio_s += len(pcm) / 2 / self.s.cfg["out_rate"]
                self.audio.put_nowait(pcm)
                if "tts" not in self.marks:
                    self.marks["tts"] = time.monotonic()
                    self.first_audio.set()

        await self.s.synthesize(self.next_chunk, sink, self.pieces)

    def heard(self, played_s: float) -> str:
        """The text of the audio up to `played_s` seconds in (a piece in proportion to its audio)."""
        out = []
        for text, a, b in self.pieces:
            if played_s >= b:
                out.append(text)
                continue
            if played_s > a:
                n = int(len(text) * (played_s - a) / max(b - a, 1e-3))
                cut = text.rfind(" ", 0, n)
                if cut > 0:
                    out.append(text[:cut])
            break
        return " ".join(out).strip()

    def cancel(self) -> None:
        if not self.task.done():
            self.task.cancel()


class Segment:
    """Audio queued for the client: a reply, a filler or a backchannel."""

    def __init__(self, kind: str, turn: int, text: str = "", data: bytes | None = None, reply: Reply | None = None):
        self.kind, self.turn, self.text, self.data, self.reply = kind, turn, text, data, reply

    async def pieces(self) -> AsyncIterator[bytes]:
        if self.data is not None:
            yield self.data
            return
        while True:
            pcm = await self.reply.audio.get()
            if pcm is None:
                return
            yield pcm


class Session:
    def __init__(self, ws: WebSocket, key: auth.Key, cfg: dict, stt: str, llm: str, tts: str) -> None:
        self.ws, self.key, self.cfg = ws, key, cfg
        self.stt, self.llm, self.tts = stt, llm, tts
        self.history: list[dict] = []
        self.turn = 0
        self.send_lock = asyncio.Lock()
        self.tasks: set[asyncio.Task] = set()
        # the microphone
        self.vad = EnergyVad(float(cfg["vad_db"]))
        # the levels of the user's answered turns (dB), for the loudness gate; they never expire on their own
        self.speech_levels: collections.deque = collections.deque(maxlen=20)
        if cfg["speech_db"] is not None:
            self.speech_levels.extend([float(cfg["speech_db"])] * 3)  # counts as three turns: new ones move it slowly
        self.utt_db: list[float] = []  # the levels of the current utterance's voiced frames
        self.regate()
        self.inres = Resampler(int(cfg["rate"]), RATE)
        self.buf = np.zeros(0, np.float32)
        self.pre: collections.deque = collections.deque(maxlen=15)  # 300 ms kept from before speech starts
        self.onset: collections.deque = collections.deque(maxlen=5)
        # the user's current utterance
        self.utt: list[np.ndarray] | None = None
        self.voiced = 0  # voiced frames in it
        self.run = self.max_run = 0  # its current and longest continuous sound, in frames
        self.silence = 0  # frames of silence since its last voiced frame
        self.speech_end = 0.0  # when its last voiced frame came in
        self.pause = 0  # goes up whenever the user speaks again after a pause: what was decided at it is stale
        self.candidate: tuple[int, int, str] | None = None  # (pause, frames, transcript) at the latest pause
        self.candidate_task: asyncio.Task | None = None
        self.partial_at = 0  # utterance frames at the last partial transcript
        self.stt_lock = asyncio.Lock()  # one transcription at a time (the worker would queue them anyway)
        self.barge = 0  # voiced frames over our own speech
        self.over = False  # the utterance was (partly) said over our own speech
        self.last_backchannel = 0.0
        self.ending = False
        # replies and playback
        self.spec: Reply | None = None  # the speculative reply
        self.spec_meaning: list[str] | None = None  # ... and the transcript it answers
        self.reply: Reply | None = None  # the confirmed reply being spoken
        self.segments: asyncio.Queue = asyncio.Queue()
        self.sending: Segment | None = None
        self.play_until = 0.0  # when the client will have played everything sent (estimated)
        self.audible = ""  # the kind of segment sent last (reply, filler, backchannel)
        self.last_seg: tuple[str, int] | None = None  # ... and its turn
        self.speaker_task = self.spawn(self.speaker())

    # ---- plumbing ----
    def spawn(self, coro: Awaitable) -> asyncio.Task:
        t = asyncio.ensure_future(coro)
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)
        return t

    async def send(self, msg: dict) -> None:
        async with self.send_lock:
            with contextlib.suppress(Exception):
                await self.ws.send_json(msg)

    def speaking(self) -> bool:
        """Is the client (probably) playing our audio, or about to?"""
        return self.sending is not None or time.monotonic() < self.play_until or not self.segments.empty()

    def post(self) -> str | None:
        return speech.post_of(TTS.models[self.tts].post, self.cfg["post"])

    def clip_key(self, text: str) -> tuple:
        return (self.tts, self.post(), self.cfg["voice"], self.cfg["speed"], self.cfg["instructions"],
                json.dumps(self.cfg["tts_options"], sort_keys=True), self.cfg["out_rate"], text)

    # ---- models ----
    async def transcribe(self, audio: np.ndarray) -> str:
        async with STT.use(self.stt) as w:
            r = await client.post(w.base + "/v1/audio/transcriptions",
                                  files={"file": ("speech.wav", wav_bytes(audio), "audio/wav")},
                                  data={"model": self.stt, "response_format": "json",
                                        **({"language": self.cfg["language"]} if self.cfg["language"] else {}),
                                        **self.cfg["stt_options"]})
        if r.status_code != 200:
            raise WorkerError(f"{self.stt} failed ({r.status_code}): {r.text[:200]}")
        return str(r.json().get("text") or "").strip()

    async def llm_stream(self, messages: list[dict]) -> AsyncIterator[str]:
        body = {"messages": messages, "stream": True, "max_tokens": 400, "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False}, **self.cfg["llm_options"]}
        async with LLM.use(self.llm) as w:
            r = await client.send(client.build_request("POST", w.base + "/v1/chat/completions", json=body), stream=True)
            try:
                if r.status_code != 200:
                    raise WorkerError(f"{self.llm} failed ({r.status_code}): "
                                      f"{(await r.aread()).decode('utf-8', 'replace')[:200]}")
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    with contextlib.suppress(ValueError, KeyError, IndexError, TypeError):
                        delta = json.loads(data)["choices"][0]["delta"].get("content")
                        if delta:
                            yield delta
            finally:
                await r.aclose()

    def tts_settings(self, cfg: dict | None = None, tts: str | None = None) -> dict:
        c = cfg or self.cfg
        return {"model": tts or self.tts, "voice": c["voice"], "speed": c["speed"], "response_format": "pcm",
                "instructions": c["instructions"], "options": dict(c["tts_options"])}

    async def synthesize(self, next_chunk: Callable[[], Awaitable[str | None]], sink: Callable[[bytes], None],
                         pieces: list) -> None:
        """Speak the chunks next_chunk() gives, one /synthesize request each (as the TTS stream does), into
        sink(out_rate PCM), recording (text, start s, end s) of each chunk in `pieces`."""
        cfg = TTS.models[self.tts]
        styles = speech.Styles.of(cfg, self.cfg["tts_options"])
        carry = speech.StyleCarry(styles)
        opts = speech.stream_options(self.tts, self.tts_settings())
        payload = {"voice": self.cfg["voice"], "speed": opts.pop("speed", self.cfg["speed"]),
                   "instructions": opts.pop("instructions", self.cfg["instructions"]), "options": opts}
        state = {"rate": 0, "bytes": 0}
        marks: list[tuple[str, int]] = []  # (chunk text, bytes of audio before it)

        def spans() -> list[tuple[str, float, float]]:
            ends = [at for _, at in marks[1:]] + [state["bytes"]]
            per_s = 2 * max(state["rate"], 1)
            return [(t, a / per_s, b / per_s) for (t, a), b in zip(marks, ends)]

        async with contextlib.AsyncExitStack() as stack:
            w = await stack.enter_async_context(TTS.use(self.tts))
            queue: list[str] = []
            spoken = ""

            async def raw() -> AsyncIterator[bytes]:
                nonlocal spoken
                while True:
                    while not queue:
                        chunk = await next_chunk()
                        if chunk is None:
                            return
                        queue.extend(speech.split_styles(chunk, styles if cfg.split_at_styles else speech.Styles()))
                    text = carry.apply(queue.pop(0))
                    if not text:
                        continue
                    options = {**payload["options"], "after": spoken[-200:]} if spoken else payload["options"]
                    r = await client.send(client.build_request(
                        "POST", w.base + "/synthesize", json={**payload, "options": options, "chunks": [text]}),
                        stream=True)
                    try:
                        if r.status_code != 200:
                            detail = (await r.aread()).decode("utf-8", "replace")
                            if r.status_code >= 500:
                                await note_failure(w, detail)
                            raise WorkerError(f"{self.tts} failed ({r.status_code}): {detail[:200]}")
                        state["rate"] = int(r.headers.get("x-sample-rate", "24000"))
                        marks.append((" ".join(styles.pattern.sub("", text).split()), state["bytes"]))
                        spoken = text
                        async for b in r.aiter_bytes():
                            state["bytes"] += len(b)
                            yield b
                    finally:
                        await r.aclose()

            src = raw()
            try:
                first = await src.__anext__()  # the worker's sample rate comes with it
            except StopAsyncIteration:
                return

            async def chained() -> AsyncIterator[bytes]:
                yield first
                async for b in src:
                    yield b

            stream: AsyncIterator[bytes] = chained()
            rate = state["rate"]
            if self.post():
                stream, rate = await speech.post_process(self.post(), stream, rate, stack)
            res = Resampler(rate, int(self.cfg["out_rate"]))
            async for b in stream:
                sink(res(b))
                pieces[:] = spans()  # a post processor keeps the length, so the source's seconds still hold
            sink(res.flush())
            pieces[:] = spans()

    async def clip(self, text: str) -> bytes:
        """A filler or backchannel in the session's voice, rendered once."""
        key = self.clip_key(text)
        if key not in CLIPS:
            out: list[bytes] = []
            given = [text]

            async def one() -> str | None:
                return given.pop() if given else None

            await self.synthesize(one, out.append, [])
            pcm = np.frombuffer(b"".join(out), dtype="<i2")
            loud = np.nonzero(np.abs(pcm) > 300)[0]
            if len(loud):  # keep 120 ms after the voice, so the reply follows closely
                pcm = pcm[: min(len(pcm), loud[-1] + int(0.12 * self.cfg["out_rate"]))]
            CLIPS[key] = pcm.tobytes()
        return CLIPS[key]

    async def prepare(self) -> None:
        """Load the models (so the first turn doesn't wait for them), then render the fillers and backchannels.
        The STT model goes last: using it warms the rest of its set (realtime-voice), which would load the LLM and
        TTS clients used last instead of this conversation's, when they aren't loaded yet."""
        for group, name in ((TTS, self.tts), (LLM, self.llm), (STT, self.stt)):
            if not group.is_loaded(name):
                await self.send({"type": "status", "loading": name})
            try:
                async with group.use(name):
                    pass
            except HTTPException as e:
                await self.send({"type": "error", "message": f"{name}: {e.detail}"})
                return
        phrases = [p for ps in self.cfg["filler_phrases"].values() for p in ps] if self.cfg["fillers"] else []
        phrases += self.cfg["backchannel_phrases"] if self.cfg["backchannel"] else []
        for p in phrases:
            try:
                await self.clip(p)
            except Exception as e:  # noqa: BLE001
                log(f"conversation: could not render {p!r}: {e}")
        await self.send({"type": "status", "ready": True, "loaded": [self.stt, self.llm, self.tts]})

    # ---- the microphone ----
    def audio_in(self, data: bytes) -> None:
        pcm = np.frombuffer(self.inres(data), dtype="<i2").astype(np.float32) / 32768
        self.buf = np.concatenate([self.buf, pcm])
        while len(self.buf) >= FRAME:
            frame, self.buf = self.buf[:FRAME], self.buf[FRAME:]
            self.frame(frame)

    def frame(self, frame: np.ndarray) -> None:
        cfg = self.cfg
        if self.utt is None:
            if cfg["deaf"] and self.speaking():
                self.onset.clear()
                return
            voiced = self.vad(frame)
            self.pre.append(frame)
            self.onset.append(voiced)
            if sum(self.onset) >= 3:  # 60 ms of speech in the last 100 ms
                self.utt = list(self.pre)
                self.voiced, self.silence, self.partial_at, self.barge = 3, 0, 0, 0
                self.over = self.speaking() and self.audible != "backchannel"
                self.run = self.max_run = 3
                self.utt_db = [self.vad.db]
                self.pause += 1
                self.speech_end = time.monotonic()
                self.spawn(self.send({"type": "speech", "speaking": True}))
            return
        voiced = self.vad(frame)
        self.utt.append(frame)
        n = len(self.utt)
        spec_frames = max(1, int(cfg["speculate_ms"]) // FRAME_MS)
        if voiced:
            if self.silence >= min(spec_frames, max(1, int(cfg["backchannel_ms"]) // FRAME_MS)):
                self.pause += 1
            self.voiced += 1
            self.utt_db.append(self.vad.db)
            self.run = self.run + 1 + self.silence if self.silence <= 1 else 1
            self.max_run = max(self.max_run, self.run)
            self.silence = 0
            self.speech_end = time.monotonic()
            if self.speaking() and self.audible != "backchannel":
                self.over = True
                if cfg["barge_in"]:
                    self.barge += 1
                    if self.barge * FRAME_MS >= cfg["barge_ms"]:
                        # Enough talking over us to look at what it is: the reply plays on unless it's an interruption
                        self.barge = -100_000  # once per utterance; the partials after it check again
                        self.partial_at = n
                        self.spawn(self.partial())
                        return
            if ((cfg["partials"] or (self.over and cfg["barge_in"])) and not self.stt_lock.locked()
                    and (n - self.partial_at) * FRAME_MS >= cfg["partial_ms"]):
                self.partial_at = n
                self.spawn(self.partial())
            return
        self.silence += 1
        if self.silence == spec_frames:
            self.candidate_task = self.spawn(self.at_pause(self.pause, n))
        if (cfg["backchannel"] and self.silence == max(1, int(cfg["backchannel_ms"]) // FRAME_MS)
                and self.voiced * FRAME_MS > 2500 and time.monotonic() - self.last_backchannel > 6
                and not self.speaking()):
            self.backchannel()
        self.check_end()

    def check_end(self) -> None:
        if self.utt is None or self.ending:
            return
        c = self.candidate if self.candidate and self.candidate[0] == self.pause else None
        limit = self.cfg["end_ms"] if c and finished(c[2]) else self.cfg["end_ms_long"]
        if self.silence * FRAME_MS >= limit:
            self.ending = True
            self.spawn(self.end_utterance(self.pause))

    async def partial(self) -> None:
        if self.utt is None:
            return
        audio = np.concatenate(self.utt)
        async with self.stt_lock:
            try:
                text = await self.transcribe(audio)
            except Exception as e:  # noqa: BLE001
                log(f"conversation partial: {e}")
                return
        if self.utt is not None and text:
            if self.cfg["partials"]:
                await self.send({"type": "transcript", "text": text, "final": False})
            if self.over and self.cfg["barge_in"] and stops(text):
                await self.interrupt("barge-in")  # a real interruption: no need to wait for the end of the utterance

    def long_enough(self) -> bool:
        return self.max_run * FRAME_MS >= self.cfg["min_sound_ms"]

    async def at_pause(self, pause: int, frames: int) -> None:
        """A pause: transcribe what was said, and start a reply on it in case the pause ends the turn."""
        if self.utt is None or not self.long_enough():
            self.check_end()
            return
        audio = np.concatenate(self.utt[:frames])
        async with self.stt_lock:
            try:
                text = await self.transcribe(audio)
            except Exception as e:  # noqa: BLE001
                await self.send({"type": "error", "message": f"transcription failed: {e}"})
                return
        if pause != self.pause or self.utt is None:
            return  # the user spoke again meanwhile
        self.candidate = (pause, frames, text)
        if text:
            await self.send({"type": "transcript", "text": text, "final": False})
        m = meaning(text)
        if self.cfg["speculate"] and m and self.spec_meaning != m and not self.ending:
            self.drop_spec("the transcript changed")
            self.spec = Reply(self, self.turn + 1, self.messages(text), speculative=True, user=text)
            self.spec_meaning = m
            await self.send({"type": "speculation", "state": "started", "text": text})
        self.check_end()

    def drop_spec(self, why: str) -> None:
        if self.spec is not None:
            self.spec.cancel()
            self.spawn(self.send({"type": "speculation", "state": "discarded", "text": self.spec.user, "why": why}))
        self.spec, self.spec_meaning = None, None

    async def end_utterance(self, pause: int) -> None:
        """The turn ended: the final transcript (the pause's, when nothing was said after it), then the reply."""
        try:
            utt, end_at, detected, silence = self.utt or [], self.speech_end, time.monotonic(), self.silence
            self.utt = None
            self.onset.clear()
            await self.send({"type": "speech", "speaking": False})
            if not self.long_enough():  # a knock, a bump, a click
                self.drop_spec("too short")
                await self.send({"type": "transcript", "text": "", "final": True, "ignored": True,
                                 "why": f"a short sound ({self.max_run * FRAME_MS} ms)"})
                return
            if self.candidate_task is not None and not self.candidate_task.done():
                with contextlib.suppress(Exception):
                    await self.candidate_task
            c = self.candidate if self.candidate and self.candidate[0] == pause else None
            if c is not None and c[1] >= len(utt) - silence:
                text, stt_at = c[2], detected
            else:
                async with self.stt_lock:
                    text = await self.transcribe(np.concatenate(utt))
                stt_at = time.monotonic()
            level, before = float(np.percentile(self.utt_db, 75)), self.turn
            await self.user_turn(text, {"speech_end": end_at, "end_detected": detected, "stt": stt_at})
            if self.turn > before:  # answered: it was the user talking
                self.speech_levels.append(level)
                self.regate()
                await self.send({"type": "level", "speech_db": round(float(np.median(self.speech_levels)), 1),
                                 "gate_db": round(self.vad.gate, 1) if self.vad.gate > -100 else None})
        except Exception as e:  # noqa: BLE001
            log(f"conversation turn: {e!r}")
            await self.send({"type": "error", "message": str(e)})
        finally:
            self.ending = False

    def regate(self) -> None:
        """Set the loudness gate from the user's speech level, once two turns (or a seeded level) show it."""
        on = self.cfg["gate"] and len(self.speech_levels) >= 2
        self.vad.gate = min(float(np.median(self.speech_levels)) - float(self.cfg["gate_db"]), -25.0) if on else -100.0

    # ---- turns ----
    def messages(self, text: str) -> list[dict]:
        system = self.cfg["system"] or INSTRUCTIONS
        cfg = TTS.models[self.tts]
        if self.cfg["expressive"] and cfg.free_form_styles:
            system += "\n" + EXPRESSIVE_FREE
        elif self.cfg["expressive"] and cfg.style_tags:
            system += "\n" + EXPRESSIVE.format(tags=", ".join(f"[{t}]" for t in cfg.style_tags))
        if self.cfg["expressive"] and cfg.sound_tags:
            system += " " + EXPRESSIVE_SOUNDS.format(tags=", ".join(f"[{t}]" for t in cfg.sound_tags))
        return [{"role": "system", "content": system}, *self.history[-int(self.cfg["max_history"]):],
                {"role": "user", "content": text}]

    async def user_turn(self, text: str, marks: dict[str, float], typed: bool = False) -> None:
        if not typed and (not meaning(text) or (self.over and only_ack(text))):
            # Noise, a hesitation, or "yeah" / "mm-hm" over a reply: not a turn, and the reply plays on.
            self.drop_spec("nothing to answer")
            if text:
                await self.send({"type": "transcript", "text": text, "final": True, "ignored": True})
            return
        if not typed and self.over and self.cfg["barge_in"]:
            await self.interrupt("barge-in")
        self.turn += 1
        n = self.turn
        await self.send({"type": "transcript", "text": text, "final": True, "turn": n, **({"typed": True} if typed else {})})
        spec, self.spec = self.spec, None
        fits = spec is not None and self.spec_meaning == meaning(text) and not spec.error
        self.spec_meaning = None
        if fits:
            spec.n, spec.marks["used"] = n, time.monotonic()
            so_far, spec.speculative = spec.text, False  # from here on its text goes out as it comes
            await self.send({"type": "speculation", "state": "used", "text": text})
            if so_far:
                await self.send({"type": "reply", "turn": n, "delta": so_far})
            r = spec
        else:
            if spec is not None:
                spec.cancel()
                await self.send({"type": "speculation", "state": "discarded", "text": spec.user,
                                 "why": "the final transcript differs"})
            r = Reply(self, n, self.messages(text))
        self.history.append({"role": "user", "content": text})
        r.user = text
        self.start_reply(r, marks)

    def start_reply(self, r: Reply, marks: dict[str, float]) -> None:
        r.marks.update(marks)
        self.reply = r
        self.spawn(self.deliver(r))

    async def deliver(self, r: Reply) -> None:
        """Queue a confirmed reply for playback, behind a filler if its audio is slow to come."""
        if self.cfg["fillers"] and r.user and not r.first_audio.is_set():
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(r.first_audio.wait(), self.cfg["filler_wait_ms"] / 1000)
            if not r.first_audio.is_set() and self.reply is r:
                phrases = self.cfg["filler_phrases"].get("question" if is_question(r.user) else "statement") or []
                ready = [p for p in phrases if self.clip_key(p) in CLIPS]  # rendering one now would be too slow
                if ready:
                    text = random.choice(ready)
                    r.marks["filler"] = time.monotonic()
                    self.segments.put_nowait(Segment("filler", r.n, text, data=CLIPS[self.clip_key(text)]))
        if self.reply is not r:
            return
        self.segments.put_nowait(Segment("reply", r.n, reply=r))
        await r.done.wait()
        if r.silent:
            self.history.append({"role": "assistant", "content": "<silent>"})
            await self.send({"type": "reply_done", "turn": r.n, "silent": True, "timings": self.timings(r)})
        elif r.error:
            await self.send({"type": "error", "turn": r.n, "message": r.error})

    async def speaker(self) -> None:
        """Send queued audio to the client one segment at a time, keeping track of what has (probably) played."""
        out_rate = int(self.cfg["out_rate"])
        while True:
            seg: Segment = await self.segments.get()
            self.sending = seg
            first = True
            try:
                async for pcm in seg.pieces():
                    now = time.monotonic()
                    if first:
                        first = False
                        if seg.kind == "reply" and self.last_seg == ("filler", seg.turn) and self.cfg["filler_gap_ms"] > 0:
                            # a pause after "Hmm." before the answer, as a person would take
                            gap = bytes(int(out_rate * self.cfg["filler_gap_ms"] / 1000) * 2)
                            async with self.send_lock:
                                await self.ws.send_bytes(gap)
                            self.play_until = max(self.play_until, now) + len(gap) / 2 / out_rate
                            now = time.monotonic()
                        self.audible, self.last_seg = seg.kind, (seg.kind, seg.turn)
                        if seg.reply is not None:
                            seg.reply.play_start = max(now, self.play_until)
                            seg.reply.marks.setdefault("sent", now)
                        await self.send({"type": "audio", "turn": seg.turn, "kind": seg.kind, "text": seg.text,
                                         "rate": out_rate})
                    async with self.send_lock:
                        await self.ws.send_bytes(pcm)
                    self.play_until = max(self.play_until, now) + len(pcm) / 2 / out_rate
                    note_activity()
                if seg.reply is not None:
                    await self.finish_reply(seg.reply)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001  (the client went away)
                log(f"conversation speaker: {e!r}")
            finally:
                self.sending = None

    async def finish_reply(self, r: Reply) -> None:
        if r.silent or r.error or not r.text.strip():
            return
        r.entry = {"role": "assistant", "content": r.text.strip()}
        self.history.append(r.entry)
        t = self.timings(r)
        await self.send({"type": "reply_done", "turn": r.n, "text": r.text.strip(), "audio_s": round(r.audio_s, 2),
                         "timings": t})
        log(f"conversation turn {r.n}: first audio {t.get('first_audio_ms')} ms after the end of speech "
            f"(reply {t.get('reply_audio_ms')} ms{', speculated' if t.get('speculated') else ''}), "
            f"{r.audio_s:.1f}s of audio")
        record(self.tts, "conversation", True, r.marks["start"], audio_s=r.audio_s, size=f"{len(r.text)} chars",
               key=self.key)

    def timings(self, r: Reply) -> dict[str, Any]:
        m = r.marks
        base = m.get("speech_end")
        if base is None:
            return {}
        out: dict[str, Any] = {f"{k}_ms": round((m[k] - base) * 1000)
                               for k in ("start", "end_detected", "stt", "llm", "chunk", "tts", "filler", "sent") if k in m}
        first = min([m[k] for k in ("filler", "sent") if k in m], default=None)
        out["first_audio_ms"] = round((first - base) * 1000) if first else None
        out["reply_audio_ms"] = round((m["sent"] - base) * 1000) if "sent" in m else None
        out["speculated"] = "used" in m
        return out

    async def interrupt(self, why: str) -> None:
        """Stop speaking now: drop the queued audio here and on the client, and keep the reply only as far as heard."""
        r = self.reply
        if not self.speaking() and (r is None or r.done.is_set()):
            return
        while not self.segments.empty():
            self.segments.get_nowait()
        self.speaker_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await self.speaker_task
        self.speaker_task = self.spawn(self.speaker())
        now = time.monotonic()
        self.play_until = now
        await self.send({"type": "clear", "why": why})
        self.reply = None
        if r is None:
            return
        heard = r.heard(max(0.0, now - r.play_start) if r.play_start else 0.0)
        r.cancel()
        full = r.text.strip()
        if not full or r.silent:
            return
        if r.entry is None:
            r.entry = {"role": "assistant", "content": ""}
            self.history.append(r.entry)
        r.entry["content"] = f"{heard} —" if heard else "—"  # what the user actually heard
        await self.send({"type": "reply_done", "turn": r.n, "text": full, "heard": heard, "interrupted": True,
                         "timings": self.timings(r)})

    def backchannel(self) -> None:
        text = random.choice(self.cfg["backchannel_phrases"] or [""])
        if self.clip_key(text) in CLIPS:
            self.last_backchannel = time.monotonic()
            self.segments.put_nowait(Segment("backchannel", self.turn, text, data=CLIPS[self.clip_key(text)]))

    async def typed(self, text: str) -> None:
        await self.interrupt("typed")
        now = time.monotonic()
        await self.user_turn(text, {"speech_end": now, "end_detected": now, "stt": now}, typed=True)

    async def close(self) -> None:
        for r in (self.spec, self.reply):
            if r is not None:
                r.cancel()
        for t in list(self.tasks):
            t.cancel()


def resolve(cfg: dict) -> tuple[str, str, str]:
    """The stt, llm and tts model names for a session's settings (aliases allowed), or a 400."""
    out = []
    for kind, group in (("stt", STT), ("llm", LLM), ("tts", TTS)):
        want = cfg.get(kind) or MODEL_DEFAULTS.get(kind)
        name = group.lookup.get(str(want).lower()) if want else group.default
        if name is None:
            raise HTTPException(400, f"unknown {kind} model '{want}'")
        out.append(name)
    return out[0], out[1], out[2]


def apply_config(cfg: dict, data: dict) -> dict:
    """`cfg` updated from a config message or query parameters and checked (the TTS and STT options against their
    models' settings); a bad value raises SettingError."""
    new = {**cfg}
    for k, v in data.items():
        if k in ("type", "token", "session", "conversation"):
            continue
        if k not in DEFAULTS:
            raise SettingError(k, f"unknown setting '{k}'")
        d = DEFAULTS[k]
        try:
            if k == "speech_db" and v not in (None, ""):
                v = float(v)
            if isinstance(v, str) and isinstance(d, (dict, list)):
                v = json.loads(v)  # query parameters arrive as text
            if isinstance(d, bool):
                v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
            elif isinstance(d, (int, float)):
                v = type(d)(float(v))
            elif isinstance(d, (dict, list)) and not isinstance(v, type(d)):
                raise ValueError
        except (TypeError, ValueError):
            raise SettingError(k, f"{k} must be {'float' if k == 'speech_db' else type(d).__name__}, not {v!r}") from None
        new[k] = None if v == "" else v
    stt, _, tts = resolve(new)
    speech.check_post(new["post"])
    speech.stream_options(tts, {"model": tts, "voice": new["voice"], "speed": new["speed"], "response_format": "pcm",
                                "instructions": new["instructions"], "options": dict(new["tts_options"])})
    settings.check(stt, STT.models[stt].settings,
                   {**({"language": new["language"]} if new["language"] else {}), **new["stt_options"]},
                   speech.STT_STANDARD)
    return new


@router.websocket("/v1/audio/conversation")
@router.websocket("/s2s/v1/conversation")
async def conversation(ws: WebSocket) -> None:
    try:
        cfg = apply_config(dict(DEFAULTS), dict(ws.query_params))
        stt, llm, tts = resolve(cfg)
        token, ip, session = auth.token_of(ws, query=True), auth.client_ip(ws), auth.session_token(ws, query=True)
        key = auth.check(token, "stt", stt, ip, session)
        auth.check(token, "llm", llm, ip, session)
        auth.check(token, "tts", tts, ip, session)
    except HTTPException as e:
        await ws.close(code=4401 if e.status_code == 401 else 4403 if e.status_code == 403 else 4400,
                       reason=str(e.detail)[:120])
        return
    except SettingError as e:
        await ws.close(code=4400, reason=str(e)[:120])
        return
    await ws.accept()
    s = Session(ws, key, cfg, stt, llm, tts)
    conv = kept(key, ws.query_params.get("conversation"))
    s.history, s.turn = conv["history"], conv["turn"]  # the same list: a reset clears the kept one too
    live = (stt, llm, tts)
    for m in live:
        SCHED.stream_opened(m)  # a live conversation: its set's models are protected while it lasts
    await s.send({"type": "ready", "stt": stt, "llm": llm, "tts": tts, "voice": cfg["voice"], "rate": cfg["rate"],
                  "out_rate": cfg["out_rate"], "turn": s.turn,
                  "history": [m for m in s.history if m["role"] in ("user", "assistant") and m["content"] != "<silent>"]})
    s.spawn(s.prepare())
    log(f"conversation opened: {stt} -> {llm} -> {tts}")
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            note_activity()
            if msg.get("bytes") is not None:
                s.audio_in(msg["bytes"])
                continue
            try:
                data = json.loads(msg.get("text") or "")
                kind = data.get("type")
            except (ValueError, AttributeError):
                await s.send({"type": "error", "message": "send JSON text messages or binary PCM16 audio"})
                continue
            if kind == "config":
                try:
                    new = apply_config(s.cfg, data)
                    models = resolve(new)
                    for g, m in zip(("stt", "llm", "tts"), models):
                        if not key.allows(g, m):
                            raise SettingError(g, f"this key may not use {m}")
                except (SettingError, HTTPException) as e:
                    await s.send({"type": "error", "message": str(getattr(e, "detail", e)),
                                  "setting": getattr(e, "setting", None)})
                    continue
                for m in live:
                    SCHED.stream_closed(m)
                live = models
                for m in live:
                    SCHED.stream_opened(m)
                s.cfg = new
                s.stt, s.llm, s.tts = models
                s.vad.margin = float(new["vad_db"])
                s.regate()
                s.inres = Resampler(int(new["rate"]), RATE)
                await s.send({"type": "config", **{k: new[k] for k in DEFAULTS if k != "system"},
                              "stt": s.stt, "llm": s.llm, "tts": s.tts})
                s.spawn(s.prepare())
            elif kind == "text":
                s.spawn(s.typed(str(data.get("text") or "")))
            elif kind == "interrupt":
                s.spawn(s.interrupt("client"))
            elif kind == "commit":  # push to talk: the turn ends now
                if s.utt is not None and not s.ending:
                    s.ending = True
                    s.spawn(s.end_utterance(s.pause))
            elif kind == "reset":
                await s.interrupt("reset")
                s.drop_spec("reset")
                s.history.clear()
                await s.send({"type": "reset"})
            else:
                await s.send({"type": "error", "message": f"unknown message type {kind!r}; use config, text, "
                              "interrupt, commit or reset"})
    except WebSocketDisconnect:
        pass
    except Exception as e:  # noqa: BLE001
        log(f"conversation error: {e!r}")
    finally:
        for m in live:
            SCHED.stream_closed(m)
        with contextlib.suppress(Exception):
            await s.interrupt("closed")  # the client stopped playing: keep a reply in the history as far as heard
        await s.close()
        conv["turn"], conv["closed"] = s.turn, time.time()
        log(f"conversation closed after {s.turn} turn(s)")
