"""Keep tool output within a character limit while it stays valid JSON. Pure functions, no I/O.

Sizes are those of the serialized JSON, so escaping is counted.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

_MARKUP_KEYS = ("html", "dom", "links")
_MIN_STRING = 50  # strings are not shortened below this; whole fields are dropped instead


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def cut_json(text: str, limit: int) -> str:
    """Cut ``text`` so that its JSON encoding (without the quotes) is at most ``limit`` characters."""
    out = text[: max(0, limit)]
    excess = len(dumps(out)) - 2 - max(0, limit)
    # Every character removed shortens the encoding by at least one.
    return out[:-excess] if excess > 0 else out


def strip_markup(value: Any, max_chars: int) -> tuple[Any, bool]:
    """Drop ``html``/``dom``/``links`` at every depth and cut each string.

    Returns the new value and whether any string was cut.
    """
    cut = False

    def walk(v: Any) -> Any:
        nonlocal cut
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items() if k not in _MARKUP_KEYS}
        if isinstance(v, list):
            return [walk(x) for x in v]
        if isinstance(v, str) and len(v) > max_chars:
            cut = True
            return v[:max_chars]
        return v

    return walk(value), cut


def _walk(value: Any) -> Iterator[tuple[Any, Any, Any]]:
    """Yield ``(container, key, child)`` for every descendant of ``value``."""
    items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()
    for key, child in items:
        yield value, key, child
        yield from _walk(child)


def fit(obj: dict[str, Any], limit: int) -> bool:
    """Shrink ``obj`` in place until it serializes to at most ``limit`` characters.

    Items are dropped from the end of the longest list (keeping at least one), then the longest strings are
    shortened, and only then are whole fields removed, largest first. Returns whether anything was removed.
    """
    size = len(dumps(obj))
    if size <= limit:
        return False

    while size > limit:
        longest = max(
            (child for _, _, child in _walk(obj) if isinstance(child, list) and len(child) > 1), key=len, default=None
        )
        if longest is None:
            break
        keep = len(longest) // 2  # halve at most, then look again for the longest list
        while len(longest) > keep and size > limit:
            size -= len(dumps(longest.pop())) + 2  # the item and its ", "

    strings = [(c, k, v) for c, k, v in _walk(obj) if isinstance(v, str) and len(v) > _MIN_STRING]
    for container, key, value in sorted(strings, key=lambda s: len(s[2]), reverse=True):
        if size <= limit:
            break
        encoded = len(dumps(value)) - 2
        container[key] = cut_json(value, max(_MIN_STRING, encoded - (size - limit)))
        size -= encoded - (len(dumps(container[key])) - 2)

    for key in sorted(obj, key=lambda k: len(dumps(obj[k])), reverse=True):
        if size <= limit:
            break
        del obj[key]
        size = len(dumps(obj))
    return True


def fit_records(head: dict[str, Any], records: list[dict[str, Any]], limit: int) -> str:
    """Serialize ``head`` plus as many whole ``records`` as fit, reporting ``returned`` and ``truncated``.

    If not even the first record fits, it is shrunk rather than returning nothing.
    """
    out: dict[str, Any] = {**head, "returned": len(records), "truncated": False, "results": []}
    size = len(dumps(out))
    kept: list[dict[str, Any]] = []
    for record in records:
        added = len(dumps(record)) + (2 if kept else 0)
        if size + added > limit:
            break
        kept.append(record)
        size += added
    shrunk = False
    if records and not kept:
        first = records[0]
        fit(first, limit - size)
        if first and len(dumps(first)) <= limit - size:
            kept, shrunk = [first], True
    out.update(returned=len(kept), truncated=shrunk or len(kept) < len(records), results=kept)
    return dumps(out)
