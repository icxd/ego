"""The global workspace: where unconscious processes compete to become a thought.

After Baars' Global Workspace Theory and its LIDA implementation: many specialist
processes (perception, drives, goals, memory, curiosity, the body…) continuously post
*candidates* — small contents with a salience. Attention scores them, modulated by
personality, mood and habituation, with a little noise. The winner takes the focus and
the runners-up form the periphery. If the winner is strong enough it *ignites*: the
contents are broadcast to the verbal process (the language model), which thinks about
them and may act. Otherwise the moment passes silently, as most moments do.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from ego.mind.personality import Personality
from ego.util import now

HABITUATION_HALF_LIFE = 300.0


@dataclass
class Candidate:
    source: str  # perception | thread | drive | goal | memory | question | reflection | body | time
    kind: str
    content: str
    salience: float
    key: str
    urgent: bool = False
    data: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "kind": self.kind,
            "content": self.content,
            "salience": round(self.salience, 3),
            "score": round(self.score, 3),
            "key": self.key,
            "urgent": self.urgent,
        }


class Attention:
    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random()
        self.habituation: dict[str, float] = {}
        self._last = now()

    def tick(self) -> None:
        t = now()
        dt = t - self._last
        self._last = t
        k = 0.5 ** (dt / HABITUATION_HALF_LIFE)
        for key in list(self.habituation):
            self.habituation[key] *= k
            if self.habituation[key] < 0.01:
                del self.habituation[key]

    def weights(self, personality: Personality, arousal: float) -> dict[str, float]:
        vigilance = 0.8 + 0.4 * arousal  # aroused minds attend outward
        reverie = 1.15 - 0.45 * arousal  # calm minds drift inward
        return {
            "perception": 1.0 * vigilance,
            "thread": 0.92,
            "reflection": 0.95,
            "body": 0.95,
            "goal": 0.62 * personality.goal_weight,
            "drive": 0.85,
            "question": 0.55 * personality.novelty_weight,
            "memory": 0.6 * reverie,
            "time": 0.7,
        }

    def compete(self, candidates: list[Candidate], personality: Personality, mood_valence: float, arousal: float) -> list[Candidate]:
        w = self.weights(personality, arousal)
        noise = personality.attention_noise
        for c in candidates:
            s = c.salience * w.get(c.source, 0.7)
            if c.source == "memory":
                # Mood congruence: we recall what matches how we feel.
                s += 0.06 * mood_valence * c.data.get("valence", 0.0)
            s -= self.habituation.get(c.key, 0.0) + 0.5 * self.habituation.get(f"kind:{c.kind}", 0.0)
            if not c.urgent:
                s += self.rng.gauss(0.0, noise)
            else:
                s += 1.0
            c.score = s
        return sorted(candidates, key=lambda c: c.score, reverse=True)

    def habituate(self, key: str, amount: float = 0.3) -> None:
        self.habituation[key] = min(1.0, self.habituation.get(key, 0.0) + amount)


@dataclass
class Workspace:
    focus: Candidate | None = None
    periphery: list[Candidate] = field(default_factory=list)
    competition: list[Candidate] = field(default_factory=list)
    last_ignition: float = 0.0
    threshold: float = 0.5

    def snapshot(self) -> dict:
        return {
            "focus": self.focus.to_dict() if self.focus else None,
            "periphery": [c.to_dict() for c in self.periphery],
            "competition": [c.to_dict() for c in self.competition[:10]],
            "threshold": round(self.threshold, 3),
            "last_ignition": self.last_ignition,
        }
