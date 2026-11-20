"""Clip picker for a VoxCPM2 voice LoRA: listen to each clip from prepare.py, fix its transcript, score it
(1 bad .. 4 great), skip it, or put it on the special list, then export VoxCPM's training manifest.

    python tools/lora/picker.py <data dir> [--port 6381]      the page, at http://127.0.0.1:6381
    python tools/lora/picker.py <data dir> --export           only write the manifest

Standard library only. Scores, flags and edited transcripts go to <data dir>/review.json as you make them
(per clip: score 1-4, special, skipped, text). Export writes <data dir>/train.jsonl from the clips scored
--min-score or better and not special ({audio, text, duration}, plus ref_audio on --ref of the rows): short kept
lines that follow each other in the source are joined into clips of --join to --join-max seconds (they keep the
0.3 s of silence around each line), since a 1-2 s line teaches little about pacing. Joined audio goes to train/.
The special list (heavy breathing and other sounds to try later) goes to special.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import wave
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).parent
UI = HERE.parent.parent / "server" / "ui"  # the Memorize stylesheet and icons
lock = threading.Lock()


def load(data: Path) -> tuple[list[dict], dict]:
    clips = json.loads((data / "clips.json").read_text(encoding="utf-8"))
    review_file = data / "review.json"
    review = json.loads(review_file.read_text(encoding="utf-8")) if review_file.exists() else {}
    return clips, review


FIELDS = ("score", "special", "skipped", "text")
API = 2  # the page checks it: an older server would drop these fields


def save_review(data: Path, review: dict) -> None:
    """Written to a temp file and swapped in, so a crash mid-write leaves the previous version."""
    tmp = data / "review.json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(review, indent=1, ensure_ascii=False))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(data / "review.json")


def number(cid: str) -> tuple[str, int]:
    source, _, n = cid.rpartition("-")
    return source, int(n)


def read_pcm(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as w:
        return w.readframes(w.getnframes()), w.getframerate()


def export(data: Path, join: float = 4.0, join_max: float = 12.0, ref: float = 0.4, min_score: int = 2,
           seed: int = 0) -> dict:
    """Writes train.jsonl from the clips scored min_score or better (not special), and special.jsonl. Returns counts
    for the page."""
    clips, review = load(data)
    kept, special = [], []
    for c in clips:
        r = review.get(c["id"], {})
        text = " ".join((r.get("text") if r.get("text") is not None else c.get("text", "")).split())
        if r.get("special"):
            special.append({"audio": str((data / c["file"]).resolve()), "text": text, "duration": c["duration"],
                            "score": r.get("score")})
        elif (r.get("score") or 0) >= min_score and text:
            kept.append({**c, "text": text})
    with open(data / "special.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for row in special:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    # Groups of lines that follow each other in the source, each at least `join` s (when there are enough) and at
    # most join_max s. A line that is long enough stays on its own.
    groups: list[list[dict]] = []
    for c in kept:
        g = groups[-1] if groups else None
        follows = g is not None and number(g[-1]["id"])[0] == number(c["id"])[0] \
            and number(c["id"])[1] == number(g[-1]["id"])[1] + 1
        g_len = sum(x["duration"] for x in g) if g else 0
        if follows and g_len < join and c["duration"] < join and g_len + c["duration"] <= join_max:
            g.append(c)
        else:
            groups.append([c])
    out_dir = data / "train"
    out_dir.mkdir(exist_ok=True)
    for old in out_dir.glob("*.wav"):
        old.unlink()
    rows = []
    for g in groups:
        if len(g) == 1:
            audio = (data / g[0]["file"]).resolve()
        else:
            audio = (out_dir / f"{g[0]['id']}+{len(g) - 1}.wav").resolve()
            frames, rate = b"", 0
            for c in g:
                pcm, rate = read_pcm(data / c["file"])
                frames += pcm
            with wave.open(str(audio), "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
                w.writeframes(frames)
        rows.append({"audio": str(audio), "text": " ".join(c["text"] for c in g),
                     "duration": round(sum(c["duration"] for c in g), 2)})
    # ref_audio: another clip of the same voice, so the LoRA also learns to follow a reference (the docs suggest
    # 30-50% of rows). 3-15 s clips make the best references.
    rng = random.Random(seed)
    pool = [r for r in rows if 3 <= r["duration"] <= 15] or rows
    with_ref = 0
    if len(pool) > 1:
        for r in rng.sample(rows, int(len(rows) * ref)):
            choice = rng.choice([p for p in pool if p is not r])
            r["ref_audio"], r["ref_duration"] = choice["audio"], choice["duration"]
            with_ref += 1
    # Every row gets the column so the dataset has one schema; null = no reference.
    for r in rows:
        r.setdefault("ref_audio", None)
        r.setdefault("ref_duration", 0.0)
    with open(data / "train.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    minutes = sum(r["duration"] for r in rows) / 60
    return {"lines": len(kept), "rows": len(rows), "joined": sum(len(g) > 1 for g in groups), "with_ref": with_ref,
            "minutes": round(minutes, 1), "special": len(special), "path": str((data / "train.jsonl").resolve())}


def samples_page(data: Path) -> str:
    """sample.py's renders: per run, one row per test line, one column per checkpoint (base = no LoRA)."""
    from html import escape

    parts = []
    for run in sorted((data / "runs").glob("*/samples")):
        lines = json.loads((run / "lines.json").read_text(encoding="utf-8")) if (run / "lines.json").exists() else []
        folders = sorted((p for p in run.iterdir() if p.is_dir()), key=lambda p: (p.name != "base", p.name))
        head = "".join(f"<th>{escape(f.name.replace('step_', '').lstrip('0') or f.name)}</th>" for f in folders)
        rows = []
        for n, text in enumerate(lines, 1):
            cells = []
            for f in folders:
                btns = [f'<button class="chip" data-src="/runs/{run.parent.name}/samples/{f.name}/{w.name}">'
                        f'{w.stem.split("-", 1)[1]}</button>' for w in sorted(f.glob(f"{n}-*.wav"))]
                cells.append(f"<td>{''.join(btns)}</td>")
            rows.append(f"<tr><td class='line'>{escape(text)}</td>{''.join(cells)}</tr>")
        parts.append(f"<section class='panel'><h2>{escape(run.parent.name)}</h2><div class='scroll'><table>"
                     f"<tr><th>Line</th>{head}</tr>{''.join(rows)}</table></div></section>")
    body = "".join(parts) or "<p class='muted'>No samples yet: run tools/lora/sample.py.</p>"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>LoRA samples</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><link rel="stylesheet" href="/ui/app.css">
<style>main{{padding:16px;display:flex;flex-direction:column;gap:14px}} table{{border-collapse:collapse}}
td,th{{padding:6px 8px;border-bottom:1px solid var(--border);text-align:left;vertical-align:top;white-space:nowrap}}
td.line{{white-space:normal;min-width:260px;max-width:420px}} td .chip{{margin-right:4px}} .scroll{{overflow:auto}}
.chip.playing{{color:var(--ember)}}</style></head><body>
<header class="topbar"><div class="brand"><span class="logo"></span>LoRA samples</div>
<div class="head-right"><a class="btn btn-ghost" style="text-decoration:none" href="/">Clip picker</a></div></header><main>{body}</main>
<script>const a=new Audio();let cur=null;document.onclick=e=>{{const b=e.target.closest('[data-src]');if(!b)return;
if(cur===b&&!a.paused){{a.pause();return;}}cur?.classList.remove('playing');cur=b;b.classList.add('playing');
a.src=b.dataset.src;a.play();}};a.onended=()=>cur?.classList.remove('playing');</script></body></html>"""


class Handler(SimpleHTTPRequestHandler):
    data: Path

    def log_message(self, *args) -> None:
        pass

    def send_json(self, obj, status=HTTPStatus.OK) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path, ctype: str) -> None:
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        body = path.read_bytes()
        start, end = 0, len(body) - 1
        m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if m and (m.group(1) or m.group(2)):  # seeking in <audio> needs ranges
            start = int(m.group(1)) if m.group(1) else len(body) - int(m.group(2))
            end = int(m.group(2)) if m.group(1) and m.group(2) else len(body) - 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
        else:
            self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-store" if ctype.startswith("text/html") else "max-age=3600")
        self.end_headers()
        self.wfile.write(body[start:end + 1])

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path == "/":
            self.send_file(HERE / "picker.html", "text/html; charset=utf-8")
        elif path == "/api/clips":
            clips, review = load(self.data)
            self.send_json({"api": API, "name": self.data.name, "clips": clips, "review": review})
        elif path.startswith("/clips/") and re.fullmatch(r"/clips/[\w.+-]+\.wav", path):
            self.send_file(self.data / path.lstrip("/"), "audio/wav")
        elif path == "/samples":
            body = samples_page(self.data).encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif re.fullmatch(r"/runs/[\w.-]+/samples/[\w.-]+/[\w.-]+\.wav", path):
            self.send_file(self.data / path.lstrip("/"), "audio/wav")
        elif re.fullmatch(r"/ui/[\w.-]+\.(css|svg|png)", path):
            ext = path.rsplit(".", 1)[1]
            self.send_file(UI / path[4:], {"css": "text/css", "svg": "image/svg+xml", "png": "image/png"}[ext])
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/api/review":
            # {ids: [...], score?, special?, skipped?, text?}; null removes the field (a null text goes back to
            # Whisper's)
            with lock:
                _, review = load(self.data)
                for cid in body["ids"]:
                    r = review.setdefault(cid, {})
                    for key in FIELDS:
                        if key in body:
                            if body[key] is None:
                                r.pop(key, None)
                            else:
                                r[key] = body[key]
                    if not r:
                        review.pop(cid)
                save_review(self.data, review)
            self.send_json({"ok": True})
        elif self.path == "/api/export":
            with lock:
                self.send_json(export(self.data, float(body.get("join", 4.0)), float(body.get("join_max", 12.0)),
                                      float(body.get("ref", 0.4)), int(body.get("min_score", 2))))
        else:
            self.send_error(HTTPStatus.NOT_FOUND)



def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--port", type=int, default=6381)
    ap.add_argument("--export", action="store_true", help="write train.jsonl and exit")
    ap.add_argument("--join", type=float, default=4.0)
    ap.add_argument("--join-max", type=float, default=12.0)
    ap.add_argument("--ref", type=float, default=0.4, help="share of rows with a ref_audio")
    ap.add_argument("--min-score", type=int, default=2, help="lowest score exported (1 bad, 2 decent, 3 good, 4 great)")
    args = ap.parse_args()
    if args.export:
        print(json.dumps(export(args.data, args.join, args.join_max, args.ref, args.min_score), indent=1))
        return
    Handler.data = args.data
    print(f"clip picker for {args.data} on http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
