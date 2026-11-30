"""A tiny, deterministic YAML emitter for generated manifests.

Why not ``yaml.safe_dump``? The static calculator must produce byte-identical
manifests in JavaScript, so both sides implement the same small subset:
mappings (insertion order), sequences, strings, integers and booleans.
Strings are emitted plain when unambiguous and JSON-quoted otherwise (a JSON
string is a valid YAML double-quoted scalar).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import TypeGuard

YamlValue = str | int | bool | None | Sequence["YamlValue"] | Mapping[str, "YamlValue"]

_PLAIN = re.compile(r"^[A-Za-z_/][A-Za-z0-9_./-]*$")
_RESERVED = frozenset({"true", "false", "yes", "no", "on", "off", "null", "y", "n", "~"})


def _scalar(value: str | int | bool | None) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if _PLAIN.match(value) and value.lower() not in _RESERVED:
        return value
    return json.dumps(value, ensure_ascii=False)


def _is_scalar(value: YamlValue) -> TypeGuard[str | int | bool | None]:
    return value is None or isinstance(value, str | int | bool)


def _emit(value: YamlValue, indent: int, lines: list[str]) -> None:
    pad = " " * indent
    if isinstance(value, Mapping):
        for key, item in value.items():
            if _is_scalar(item):
                lines.append(f"{pad}{_scalar(key)}: {_scalar(item)}")
            elif isinstance(item, Mapping | list | tuple) and len(item) == 0:
                lines.append(f"{pad}{_scalar(key)}: {'{}' if isinstance(item, Mapping) else '[]'}")
            else:
                lines.append(f"{pad}{_scalar(key)}:")
                _emit(item, indent + 2, lines)
        return
    if isinstance(value, list | tuple):
        for item in value:
            if _is_scalar(item):
                lines.append(f"{pad}- {_scalar(item)}")
            else:
                sub: list[str] = []
                _emit(item, indent + 2, sub)
                first = sub[0]
                lines.append(f"{pad}- {first[indent + 2 :]}")
                lines.extend(sub[1:])
        return
    raise TypeError(f"unsupported YAML value: {value!r}")


def dump(value: Mapping[str, YamlValue]) -> str:
    """Serialise one document (a mapping) to YAML text ending in a newline."""
    lines: list[str] = []
    _emit(value, 0, lines)
    return "\n".join(lines) + "\n"


def dump_all(documents: Sequence[Mapping[str, YamlValue]], header: Sequence[str] = ()) -> str:
    """Serialise several documents separated by ``---`` with optional ``#`` header comments."""
    head = "".join(f"# {line}\n" for line in header)
    return head + "---\n".join(dump(doc) for doc in documents)
