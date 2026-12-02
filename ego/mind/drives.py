"""Homeostatic drives: the being's intrinsic motivation.

Each drive is a need level in [0, 1] that rises on its own and is satisfied by specific
experiences. Nothing tells the being *what* to want; drives only make certain kinds of
thoughts more pressing, and the attention competition does the rest.

Energy is special: every verbal thought costs energy and it recovers over time, faster
during sleep. It is both a biological metaphor and the throttle on model usage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ego.util import clamp

# Base growth per hour; multiplied by personality-derived rates.
BASE_GROWTH = {
    "curiosity": 0.35,  # wanting to learn/explore something new
    "social": 0.22,  # wanting contact with the person
    "competence": 0.25,  # wanting to make or accomplish something
    "coherence": 0.0,  # rises with unreflected experience, not with time
}

DRIVE_DESCRIPTIONS = {
    "curiosity": "the urge to explore and learn something new",
    "social": "the wish for contact with the person you live with",
    "competence": "the need to make, fix or accomplish something",
    "coherence": "the need to make sense of recent experience",
}


@dataclass
class Drives:
    levels: dict[str, float] = field(default_factory=lambda: {"curiosity": 0.6, "social": 0.3, "competence": 0.4, "coherence": 0.1})
    energy: float = 1.0
    trend: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "Drives":
        x = cls()
        x.levels.update({k: float(v) for k, v in d.get("levels", {}).items() if k in x.levels})
        x.energy = float(d.get("energy", 1.0))
        return x

    def to_dict(self) -> dict:
        return {"levels": {k: round(v, 4) for k, v in self.levels.items()}, "energy": round(self.energy, 4), "trend": self.trend}

    def tick(self, dt: float, rates: dict[str, float], energy_recovery_per_hour: float, asleep: bool, observed: bool) -> None:
        hours = dt / 3600.0
        for name, base in BASE_GROWTH.items():
            mult = rates.get(name, 1.0)
            if name == "social":
                # Being watched makes contact more salient; sleeping suppresses it.
                mult *= 1.6 if observed else 1.0
            if asleep:
                mult *= 0.25
            before = self.levels[name]
            self.levels[name] = clamp(before + base * mult * hours * (1.0 - before * 0.5))
            self.trend[name] = self.levels[name] - before
        recovery = energy_recovery_per_hour * (2.5 if asleep else 1.0)
        self.energy = clamp(self.energy + recovery * hours)

    def satisfy(self, name: str, amount: float) -> None:
        if name in self.levels:
            self.levels[name] = clamp(self.levels[name] - amount)

    def frustrate(self, name: str, amount: float) -> None:
        if name in self.levels:
            self.levels[name] = clamp(self.levels[name] + amount)

    def spend(self, cost: float) -> None:
        self.energy = clamp(self.energy - cost)

    def describe(self) -> str:
        parts = [f"{k} {v:.2f}{_arrow(self.trend.get(k, 0))}" for k, v in self.levels.items()]
        return f"energy {self.energy:.2f}; drives: " + ", ".join(parts)


def _arrow(trend: float) -> str:
    if trend > 1e-5:
        return "↑"
    if trend < -1e-5:
        return "↓"
    return ""
