"""Command lines in the config: llama-swap style ${name} macros, and splitting a command string into words."""
from __future__ import annotations

import os
import re
import shlex
import sys

MACRO = re.compile(r"\$\{([\w.-]+)\}")
SEARCH = re.compile(r"\$\{([\w.-]+)\}([^\s\"',$]*)")  # a macro and the path that follows it
PLATFORM = "windows" if sys.platform == "win32" else "linux"
# Always defined: ${python} is a worker's own venv Python, relative to its cwd.
BUILTIN = {"python": ".venv/Scripts/python.exe" if PLATFORM == "windows" else ".venv/bin/python"}


def macro_value(name: str, value: object) -> str | list[str]:
    """A macro from the config: text, or {windows: ..., linux: ...} for what differs per machine (paths).
    A value starting with ~ is in the home folder. A list is a search path of folders (apply_macros)."""
    if isinstance(value, dict):
        if PLATFORM not in value:
            raise ValueError(f"macro {name} has no value for {PLATFORM}")
        value = value[PLATFORM]
    if isinstance(value, list):
        return [str(macro_value(name, v)) for v in value]
    text = str(value)
    return os.path.expanduser(text) if text.startswith("~") else text


def for_platform(value: object) -> object:
    """A setting that may differ per system, {windows: ..., linux: ...}; anything else as it is. A missing system's
    value is None."""
    return value.get(PLATFORM) if isinstance(value, dict) and set(value) <= {"windows", "linux"} else value


def apply_macros(text: str, macros: dict[str, str | list[str]]) -> str:
    """Replace ${name} with its macro; macros may use other macros. ${PORT} is left for the worker's port.
    A search-path macro (a list of folders) becomes the first folder that has the path after it, else the last one:
    ${models}/qwen/x.gguf with [/mnt/fast, ~/files] uses the fast disk for the files it has."""
    def pick(m: re.Match) -> str:
        roots, rest = macros[m.group(1)], m.group(2)
        return next((r for r in roots if os.path.exists(r + rest)), roots[-1]) + rest

    def plain(m: re.Match) -> str:
        value = macros.get(m.group(1))
        return m.group(0) if value is None or isinstance(value, list) or m.group(1) == "PORT" else value

    for _ in range(10):  # a macro's value may hold other macros, search paths too
        new = SEARCH.sub(lambda m: pick(m) if isinstance(macros.get(m.group(1)), list) else m.group(0), text)
        new = MACRO.sub(plain, new)
        if new == text:
            break
        text = new
    return text


def split_cmd(cmd: str) -> list[str]:
    """A command line as words: Windows paths keep their backslashes, quotes group words and are removed."""
    parts = shlex.split(cmd, posix=False)
    return [p[1:-1] if len(p) >= 2 and p[0] == p[-1] and p[0] in "\"'" else p for p in parts]
