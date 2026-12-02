"""Small shared helpers."""

from __future__ import annotations

import json
import math
import re
import time
from datetime import datetime
from typing import Any


def now() -> float:
    return time.time()


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return lo
    if math.isnan(x):
        return lo
    return max(lo, min(hi, x))


def decay(value: float, target: float, dt: float, half_life: float) -> float:
    """Exponential relaxation of ``value`` toward ``target`` over ``dt`` seconds."""
    if half_life <= 0:
        return target
    k = 0.5 ** (dt / half_life)
    return target + (value - target) * k


def human_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, s = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m"
    hours, m = divmod(minutes, 60)
    if hours < 48:
        return f"{hours}h {m}m" if m else f"{hours}h"
    days, h = divmod(hours, 24)
    return f"{days}d {h}h" if h else f"{days}d"


def ago(ts: float | None, ref: float | None = None) -> str:
    if not ts:
        return "never"
    return human_duration((ref or now()) - ts) + " ago"


def part_of_day(dt: datetime) -> str:
    h = dt.hour
    if 5 <= h < 12:
        return "morning"
    if 12 <= h < 17:
        return "afternoon"
    if 17 <= h < 22:
        return "evening"
    return "night"


def truncate(text: str, limit: int) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.M)


def extract_json(text: str) -> Any:
    """Leniently extract the first JSON object from model output.

    Handles reasoning blocks, markdown fences, prose before/after, and trailing commas.
    Raises ``ValueError`` if nothing parseable is found.
    """
    if text is None:
        raise ValueError("empty response")
    text = _THINK_RE.sub("", text).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    stripped = _FENCE_RE.sub("", text).strip()
    try:
        return json.loads(stripped)
    except Exception:
        pass
    start = stripped.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(stripped)):
            c = stripped[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    candidate = stripped[start : i + 1]
                    for attempt in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
                        try:
                            return json.loads(attempt)
                        except Exception:
                            continue
                    break
        start = stripped.find("{", start + 1)
    raise ValueError("no JSON object found in model output")


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)
