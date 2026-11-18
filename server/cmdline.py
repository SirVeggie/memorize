"""Command lines in the config: llama-swap style ${name} macros, and splitting a command string into words."""
from __future__ import annotations

import re
import shlex

MACRO = re.compile(r"\$\{([\w.-]+)\}")


def apply_macros(text: str, macros: dict[str, str]) -> str:
    """Replace ${name} with its macro; macros may use other macros. ${PORT} is left for the worker's port."""
    for _ in range(10):
        new = MACRO.sub(lambda m: macros.get(m.group(1), m.group(0)) if m.group(1) != "PORT" else m.group(0), text)
        if new == text:
            break
        text = new
    return text


def split_cmd(cmd: str) -> list[str]:
    """A command line as words: Windows paths keep their backslashes, quotes group words and are removed."""
    parts = shlex.split(cmd, posix=False)
    return [p[1:-1] if len(p) >= 2 and p[0] == p[-1] and p[0] in "\"'" else p for p in parts]
