"""Convert a llama-swap config.yaml into Memorize's llm.yaml (the LLM models, included from config.yaml).

    python tools/import_llama_swap.py <llama-swap config.yaml> [--cwd <llama-swap's working directory>] [-o llm.yaml]

Memorize reads llama-swap's macros the same way (${name}, also inside other macros and per-model macros), so models
keep their shape. What changes:
  - each model gets its own free port: ${PORT}. The fixed port macro (and `proxy:`) are dropped.
  - ttl, aliases, env, checkEndpoint (-> health) and the health check timeout carry over; globalTTL becomes the default.
  - relative paths in commands resolve from `cwd`, set for all models under llm.defaults (llama-swap's working folder).
  - a description is generated from the model file, context size and options.
Groups, matrix, hooks, filters and API keys aren't converted (Memorize schedules memory itself; keys are made in its
web UI). They're listed at the end, if the config uses them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from cmdline import apply_macros, split_cmd  # noqa: E402


class Block(str):
    """A string written as a YAML | block."""


yaml.add_representer(Block, lambda d, s: d.represent_scalar("tag:yaml.org,2002:str", s, style="|"))
yaml.add_representer(str, lambda d, s: d.represent_scalar("tag:yaml.org,2002:str", s,
                                                          style="|" if "\n" in s else None))


def port_free(text: str, port_macro: str | None) -> str:
    if port_macro:
        text = text.replace("${" + port_macro + "}", "${PORT}")
    return text


def describe(cmd: list[str]) -> str:
    def value(*flags: str) -> str | None:
        for i, a in enumerate(cmd[:-1]):
            if a in flags:
                return cmd[i + 1]
        return None

    model = value("-m", "--model")
    parts = [Path(model).stem if model else "llama-server"]
    ctx = value("-c", "--ctx-size")
    if ctx and ctx.isdigit():
        parts.append(f"{round(int(ctx) / 1000)}k context")
    if value("--mmproj"):
        parts.append("vision" + (" (projector on CPU)" if "--no-mmproj-offload" in cmd else ""))
    spec = value("--spec-type")
    if spec:
        parts.append({"draft-mtp": "MTP", "ngram-mod": "n-gram speculation"}.get(spec, spec))
    if value("--reasoning") == "off" or value("--reasoning-budget") == "0":
        parts.append("thinking off")
    return " · ".join(parts)


def convert(src: Path, cwd: Path) -> tuple[dict, list[str]]:
    raw = yaml.safe_load(src.read_text(encoding="utf-8")) or {}
    notes = []
    macros = {str(k): str(v) for k, v in (raw.get("macros") or {}).items()}
    # The macro that holds the fixed port all models share (port: 9999 with --port ${port}): it becomes ${PORT}.
    port_macro = next((k for k, v in macros.items() if k.lower() == "port" and v.strip().isdigit()), None)
    out_macros = {k: port_free(v, port_macro) for k, v in macros.items() if k != port_macro}
    defaults: dict = {"cwd": str(cwd)}
    if raw.get("globalTTL") is not None:
        defaults["ttl"] = int(raw["globalTTL"])
    if raw.get("healthCheckTimeout") is not None:
        defaults["startTimeout"] = int(raw["healthCheckTimeout"])
    models = {}
    for name, m in (raw.get("models") or {}).items():
        m = m or {}
        local = {str(k): port_free(str(v), port_macro) for k, v in (m.get("macros") or {}).items()}
        cmd = " ".join(port_free(str(m.get("cmd", "")), port_macro).split())  # one line; macros keep their newlines
        entry: dict = {}
        full = split_cmd(apply_macros(cmd, {**out_macros, **local}))
        entry["description"] = describe(full)
        if m.get("aliases"):
            entry["aliases"] = list(m["aliases"])
        if m.get("ttl") is not None:
            entry["ttl"] = int(m["ttl"])
        if m.get("checkEndpoint") and m["checkEndpoint"] != "none":
            entry["health"] = str(m["checkEndpoint"])
        if m.get("env"):
            entry["env"] = dict(str(e).split("=", 1) for e in m["env"])
        if local:
            entry["macros"] = local
        entry["cmd"] = cmd
        for unused in ("filters", "useModelName", "concurrencyLimit", "cmdStop", "metadata", "unlisted"):
            if m.get(unused) is not None:
                notes.append(f"{name}: `{unused}` isn't supported and was left out")
        models[name] = entry
    for unused in ("groups", "matrix", "hooks", "profiles", "apiKeys"):
        if raw.get(unused):
            notes.append(f"`{unused}` isn't converted" + (" (create keys in the web UI)" if unused == "apiKeys" else ""))
    return {"macros": out_macros, "llm": {"defaults": defaults, "models": models}}, notes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--cwd", type=Path, help="llama-swap's working directory (default: the config's folder)")
    ap.add_argument("-o", "--output", type=Path, default=Path(__file__).resolve().parent.parent / "llm.yaml")
    args = ap.parse_args()
    data, notes = convert(args.config, (args.cwd or args.config.parent).resolve())
    head = (f"# LLM models (llama-server), included from config.yaml. Converted from {args.config}\n"
            "# by tools/import_llama_swap.py; edit freely. ${PORT} is each model's own port; ${name} are macros\n"
            "# (global ones here, or per model), as in llama-swap. Every LLM gets its own slot, so several can stay\n"
            "# loaded when they fit; the scheduler decides (config.yaml budget and sets).\n\n")
    args.output.write_text(head + yaml.dump(data, sort_keys=False, allow_unicode=True, width=120), encoding="utf-8")
    print(f"wrote {len(data['llm']['models'])} models to {args.output}")
    for n in notes:
        print("note:", n)


if __name__ == "__main__":
    main()
