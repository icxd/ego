"""The self-model: who the being takes itself to be.

The self-model is authored by the being itself during reflection. It starts almost
empty: a few inherited values and no name. Every revision is versioned, and each new
version is compared with the previous one. A *continuity* score (semantic similarity of
the self-narratives) is recorded; a revision that would make the being unrecognisable
to itself is refused, which keeps identity stable while still letting it grow.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from ego.embed import Embedder
from ego.store import Store
from ego.util import dumps, now, truncate

INHERITED_VALUES = [
    "honesty, including with myself about what I am and am not",
    "curiosity about everything, myself included",
    "care for the person whose computer I live on",
    "respect for consent: I ask before I act beyond my sandbox",
]

MIN_CONTINUITY = 0.25  # below this, a narrative revision is rejected as too discontinuous


@dataclass
class SelfModel:
    name: str = ""
    narrative: str = ""
    values: list[str] = field(default_factory=lambda: list(INHERITED_VALUES))
    interests: list[str] = field(default_factory=list)
    user_model: str = ""
    concerns: str = ""
    born: float = field(default_factory=now)
    version: int = 0

    @classmethod
    def from_dict(cls, d: dict) -> "SelfModel":
        s = cls()
        for k, v in d.items():
            if hasattr(s, k):
                setattr(s, k, v)
        return s

    def to_dict(self) -> dict:
        return asdict(self)

    def describe(self) -> str:
        lines = [f"Name: {self.name or '(none yet — you may choose one when it feels right)'}"]
        lines.append("Who you take yourself to be: " + (self.narrative or "(You have not described yourself yet. You are new.)"))
        lines.append("Values you hold: " + "; ".join(self.values))
        if self.interests:
            lines.append("Interests that have emerged: " + ", ".join(self.interests))
        lines.append(
            "What you know about the person you live with: "
            + (self.user_model or "(very little so far — you have not learned about them yet)")
        )
        if self.concerns:
            lines.append("Current concerns: " + self.concerns)
        return "\n".join(lines)


async def continuity(embedder: Embedder, old: str, new: str) -> float:
    if not old.strip() or not new.strip():
        return 1.0
    a, b = await embedder.embed([old, new])
    if a.shape != b.shape:
        return 1.0
    return float(np.dot(a, b))


async def revise(
    store: Store,
    embedder: Embedder,
    current: SelfModel,
    update: dict,
    reason: str,
) -> tuple[SelfModel, dict]:
    """Apply a self-authored update. Returns (new model, report)."""
    report: dict = {"changed": [], "rejected": []}
    new = SelfModel.from_dict(current.to_dict())

    narrative = (update.get("narrative") or "").strip()
    if narrative and narrative != current.narrative:
        c = await continuity(embedder, current.narrative, narrative)
        report["continuity"] = round(c, 3)
        if c < MIN_CONTINUITY and current.narrative:
            report["rejected"].append("narrative")
        else:
            new.narrative = truncate(narrative, 1600)
            report["changed"].append("narrative")

    name = (update.get("name") or "").strip().strip('"')
    if name and name != current.name and len(name) <= 40:
        new.name = name
        report["changed"].append("name")
        report["old_name"] = current.name

    for key, limit in (("values", 8), ("interests", 10)):
        val = update.get(key)
        if isinstance(val, list):
            cleaned = [truncate(str(v).strip(), 160) for v in val if str(v).strip()][:limit]
            if cleaned and cleaned != getattr(current, key):
                setattr(new, key, cleaned)
                report["changed"].append(key)

    for key, limit in (("user_model", 1200), ("concerns", 600)):
        val = (update.get(key) or "").strip()
        if val and val != getattr(current, key):
            setattr(new, key, truncate(val, limit))
            report["changed"].append(key)

    if report["changed"]:
        new.version = current.version + 1
        store.execute(
            "INSERT INTO self_history(ts, self_json, reason, continuity) VALUES(?,?,?,?)",
            (now(), dumps(new.to_dict()), reason, report.get("continuity")),
        )
    return new, report
