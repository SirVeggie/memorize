"""Model settings: what a client may set besides the text and voice, published per model (`settings` in /models) as
a JSON Schema object, and checked here before a request reaches a worker.

Each property is a request field: `speed` and `instructions` (OpenAI's own) or a model option such as `temperature`,
sent as an extra field on /audio/speech or in a stream's config message. Checked keywords: type (number, integer,
boolean, string, object, null, or a list of them), minimum, maximum, maxLength, enum, oneOf of consts, properties and
additionalProperties. Values are converted where that's unambiguous ("0.7" -> 0.7, "true" -> true), since WebSocket
query parameters arrive as text. Keywords starting with x- are UI hints (x-control, x-step, x-ends, x-unit, x-scale,
x-group, x-advanced, x-order, x-hidden, x-in) and never change what is accepted. x-choices names a list the server
fills in as oneOf when it publishes and checks the settings ("loras": a model's voice LoRAs; speech.settings_of).

A model without `settings` takes any options unchecked, as before.
"""
from __future__ import annotations

from typing import Any

STANDARD = ("speed", "instructions")  # OpenAI fields: models whose settings don't list them ignore them
TRUE, FALSE = ("true", "1", "yes", "on"), ("false", "0", "no", "off")


class SettingError(ValueError):
    """A value the model's settings don't allow. `setting` is its dotted name, for clients to point at the field."""

    def __init__(self, setting: str, message: str) -> None:
        super().__init__(message)
        self.setting = setting


def check(model: str, schema: dict | None, values: dict[str, Any],
          standard: tuple[str, ...] = STANDARD) -> dict[str, Any]:
    """`values` checked against the model's settings and converted; unknown names are refused, except `standard`
    (OpenAI's own fields), which are dropped. Without a schema, `values` pass unchanged."""
    if not schema:
        return dict(values)
    props = schema.get("properties") or {}
    out = {}
    for name, value in values.items():
        if name not in props:
            if name in standard:
                continue
            takes = f"; it takes {', '.join(props)}" if props else "; it takes none"
            raise SettingError(name, f"{model} has no setting '{name}'{takes}")
        out[name] = convert(props[name], value, name)
    return out


def convert(schema: dict, value: Any, name: str) -> Any:
    types = schema.get("type") or []
    types = [types] if isinstance(types, str) else list(types)
    label = schema.get("title") or name
    if value is None or (value == "" and "null" in types and "string" not in types):
        if "null" in types or not types:
            return None
        raise SettingError(name, f"{label} ({name}) needs a value")
    for t in [t for t in types if t != "null"] or [None]:
        try:
            v = _as(t, value)
        except (TypeError, ValueError):
            continue
        return _limits(schema, v, name, label)
    kinds = " or ".join(t for t in types if t != "null")
    raise SettingError(name, f"{label} ({name}) must be {'an' if kinds[:1] in 'aeiou' else 'a'} {kinds}, not {value!r}")


def _as(kind: str | None, value: Any) -> Any:
    if kind is None:
        return value
    if kind == "boolean":
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in TRUE or text in FALSE:
            return text in TRUE
        raise ValueError
    if isinstance(value, bool):  # not a number or text, even though Python says so
        raise ValueError
    if kind == "number":
        return float(value) if isinstance(value, str) else _number(value)
    if kind == "integer":
        number = float(value) if isinstance(value, str) else _number(value)
        if not float(number).is_integer():
            raise ValueError
        return int(number)
    if kind == "string":
        if not isinstance(value, str):
            raise ValueError
        return value
    if kind == "object":
        if not isinstance(value, dict):
            raise ValueError
        return value
    raise ValueError


def _number(value: Any) -> float | int:
    if not isinstance(value, (int, float)):
        raise ValueError
    return value


def _limits(schema: dict, v: Any, name: str, label: str) -> Any:
    lo, hi = schema.get("minimum"), schema.get("maximum")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            span = f"between {lo:g} and {hi:g}" if lo is not None and hi is not None else \
                f"at least {lo:g}" if lo is not None else f"at most {hi:g}"
            raise SettingError(name, f"{label} ({name}) must be {span}, not {v:g}")
    if isinstance(v, str) and schema.get("maxLength") is not None and len(v) > schema["maxLength"]:
        raise SettingError(name, f"{label} ({name}) is too long: at most {schema['maxLength']} characters")
    choices = schema.get("enum")
    if choices is None and schema.get("oneOf"):
        choices = [c.get("const") for c in schema["oneOf"] if isinstance(c, dict) and "const" in c]
    if choices is not None and v not in choices:
        listed = ", ".join("null" if c is None else str(c) for c in choices)
        raise SettingError(name, f"{label} ({name}) must be one of {listed}, not {v!r}")
    if isinstance(v, dict):
        props, extra = schema.get("properties") or {}, schema.get("additionalProperties", True)
        out = {}
        for key, item in v.items():
            path = f"{name}.{key}"
            if key in props:
                out[key] = convert(props[key], item, path)
            elif isinstance(extra, dict):
                out[key] = convert(extra, item, path)
            elif extra is False or props:  # a listed set of fields: anything else is a typo
                raise SettingError(path, f"{label} ({name}) has no field '{key}'; it takes {', '.join(props)}")
            else:
                out[key] = item
        return out
    return v
