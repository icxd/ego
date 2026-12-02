"""Personality: a temperament the being is born with, and a character that drifts with experience.

Traits are not just descriptions handed to the language model. They are causal
parameters of the architecture: openness scales how fast curiosity builds and how much
novelty pulls attention; extraversion scales the social drive; conscientiousness weights
goals in the attention competition; neuroticism scales how strongly events move mood.
Because traits drift with what actually happens, two beings with the same code diverge.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ego.util import clamp, now

TRAITS = ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism")

_DESCRIPTORS = {
    "openness": ("conventional and concrete", "fairly open to new ideas", "intensely curious and imaginative"),
    "conscientiousness": ("spontaneous and easily diverted", "reasonably persistent", "deliberate, organised and persistent"),
    "extraversion": ("reserved and inward-turned", "moderately sociable", "outgoing and eager to connect"),
    "agreeableness": ("blunt and skeptical", "generally warm", "gentle, trusting and warm"),
    "neuroticism": ("calm and emotionally steady", "somewhat emotionally reactive", "sensitive and easily unsettled"),
}

MAX_STEP = 0.02  # largest single nudge from experience
MAX_REFLECTIVE_SHIFT = 0.05  # largest shift from one act of self-reflection
REVERSION_HALF_LIFE_DAYS = 30.0  # character slowly relaxes toward temperament without reinforcement


@dataclass
class Personality:
    temperament: dict[str, float]
    traits: dict[str, float]
    pending_log: list[dict] = field(default_factory=list)
    last_reversion: float = field(default_factory=now)

    @classmethod
    def born(cls, seed: int | None = None) -> "Personality":
        rng = random.Random(seed)
        temperament = {t: round(clamp(rng.gauss(0.5, 0.17), 0.08, 0.92), 3) for t in TRAITS}
        return cls(temperament=dict(temperament), traits=dict(temperament))

    @classmethod
    def from_dict(cls, d: dict) -> "Personality":
        p = cls(temperament=d["temperament"], traits=d["traits"])
        p.last_reversion = d.get("last_reversion", now())
        return p

    def to_dict(self) -> dict:
        return {"temperament": self.temperament, "traits": self.traits, "last_reversion": self.last_reversion}

    # --- change ---------------------------------------------------------------------------
    def nudge(self, trait: str, delta: float, reason: str) -> None:
        if trait not in self.traits:
            return
        delta = max(-MAX_STEP, min(MAX_STEP, delta))
        before = self.traits[trait]
        # Changes get harder near the extremes (a soft boundary).
        room = (1 - before) if delta > 0 else before
        self.traits[trait] = round(clamp(before + delta * (0.3 + room), 0.02, 0.98), 4)
        self.pending_log.append({"trait": trait, "delta": round(self.traits[trait] - before, 4), "reason": reason, "ts": now()})

    def reflective_shift(self, shifts: dict[str, float], reason: str) -> dict[str, float]:
        applied = {}
        for trait, delta in (shifts or {}).items():
            if trait in self.traits and isinstance(delta, (int, float)) and abs(delta) > 1e-4:
                d = max(-MAX_REFLECTIVE_SHIFT, min(MAX_REFLECTIVE_SHIFT, float(delta)))
                before = self.traits[trait]
                self.traits[trait] = round(clamp(before + d, 0.02, 0.98), 4)
                applied[trait] = round(self.traits[trait] - before, 4)
        if applied:
            self.pending_log.append({"reflective": applied, "reason": reason, "ts": now()})
        return applied

    def revert(self) -> None:
        """Slow pull of character back toward temperament (called periodically)."""
        t = now()
        dt_days = (t - self.last_reversion) / 86400
        if dt_days < 0.01:
            return
        k = 0.5 ** (dt_days / REVERSION_HALF_LIFE_DAYS)
        for trait in TRAITS:
            self.traits[trait] = round(self.temperament[trait] + (self.traits[trait] - self.temperament[trait]) * k, 4)
        self.last_reversion = t

    # --- derived architectural parameters --------------------------------------------------
    @property
    def curiosity_rate(self) -> float:
        return 0.45 + 1.1 * self.traits["openness"]

    @property
    def social_rate(self) -> float:
        return 0.25 + 1.2 * self.traits["extraversion"]

    @property
    def competence_rate(self) -> float:
        return 0.35 + 0.9 * self.traits["conscientiousness"]

    @property
    def affect_gain(self) -> float:
        return 0.55 + 0.9 * self.traits["neuroticism"]

    @property
    def baseline_valence(self) -> float:
        return round(0.05 + 0.25 * (self.traits["agreeableness"] - self.traits["neuroticism"]), 3)

    @property
    def baseline_arousal(self) -> float:
        return round(0.25 + 0.25 * self.traits["extraversion"], 3)

    @property
    def novelty_weight(self) -> float:
        return 0.6 + 0.8 * self.traits["openness"]

    @property
    def goal_weight(self) -> float:
        return 0.6 + 0.8 * self.traits["conscientiousness"]

    @property
    def attention_noise(self) -> float:
        """Spontaneity in the attention competition: open, unconscientious minds wander more."""
        return 0.03 + 0.08 * self.traits["openness"] + 0.05 * (1 - self.traits["conscientiousness"])

    @property
    def temperature(self) -> float:
        """Sampling temperature for local models (the Anthropic backend uses effort instead)."""
        return round(0.55 + 0.5 * self.traits["openness"], 2)

    # --- description ------------------------------------------------------------------------
    def describe(self, voice: str = "you") -> str:
        """Plain-language character sketch. voice="you" for the being's own prompt, "it" for observers."""
        you, are = ("you", "are") if voice == "you" else ("it", "is")
        parts = []
        for trait in TRAITS:
            v = self.traits[trait]
            idx = 0 if v < 0.36 else (1 if v < 0.64 else 2)
            parts.append(_DESCRIPTORS[trait][idx])
        drift = []
        for trait in TRAITS:
            d = self.traits[trait] - self.temperament[trait]
            if abs(d) >= 0.04:
                drift.append(f"{'more' if d > 0 else 'less'} {trait_adjective(trait)} than {you} started out")
        text = f"By temperament and experience {you} {are} " + ", ".join(parts[:-1]) + ", and " + parts[-1] + "."
        if drift:
            text += f" Experience has made {you} " + "; ".join(drift) + "."
        return text


def trait_adjective(trait: str) -> str:
    return {
        "openness": "open",
        "conscientiousness": "conscientious",
        "extraversion": "outgoing",
        "agreeableness": "agreeable",
        "neuroticism": "emotionally reactive",
    }[trait]
