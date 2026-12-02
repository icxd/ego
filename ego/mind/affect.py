"""Core affect: a two-dimensional state (valence × arousal) that colours everything.

Affect is pushed by events (surprise, success, being ignored, being spoken to) and by
the being's own appraisals, and relaxes toward a personality-dependent baseline. A slow
moving average of affect is the being's *mood*.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ego.util import clamp, decay, now

AFFECT_HALF_LIFE = 600.0  # seconds for momentary affect to relax halfway to baseline
MOOD_HALF_LIFE = 3 * 3600.0


def quadrant_label(valence: float, arousal: float) -> str:
    if arousal > 0.62:
        if valence > 0.25:
            return "excited"
        if valence < -0.25:
            return "agitated"
        return "alert"
    if arousal < 0.28:
        if valence > 0.25:
            return "serene"
        if valence < -0.25:
            return "low"
        return "quiet"
    if valence > 0.25:
        return "content"
    if valence < -0.25:
        return "uneasy"
    return "neutral"


@dataclass
class Affect:
    valence: float = 0.1
    arousal: float = 0.35
    mood_valence: float = 0.1
    mood_arousal: float = 0.35
    label: str = "neutral"
    label_ts: float = field(default_factory=now)
    history: list[tuple[float, float, float]] = field(default_factory=list)  # (ts, v, a)

    @classmethod
    def from_dict(cls, d: dict) -> "Affect":
        a = cls()
        for k in ("valence", "arousal", "mood_valence", "mood_arousal", "label", "label_ts"):
            if k in d:
                setattr(a, k, d[k])
        a.history = [tuple(x) for x in d.get("history", [])][-240:]
        return a

    def to_dict(self) -> dict:
        return {
            "valence": round(self.valence, 4),
            "arousal": round(self.arousal, 4),
            "mood_valence": round(self.mood_valence, 4),
            "mood_arousal": round(self.mood_arousal, 4),
            "label": self.label,
            "label_ts": self.label_ts,
            "history": self.history[-240:],
        }

    def tick(self, dt: float, baseline_valence: float, baseline_arousal: float, asleep: bool) -> None:
        target_arousal = baseline_arousal * (0.4 if asleep else 1.0)
        self.valence = decay(self.valence, baseline_valence, dt, AFFECT_HALF_LIFE)
        self.arousal = decay(self.arousal, target_arousal, dt, AFFECT_HALF_LIFE * (0.5 if asleep else 1.0))
        self.mood_valence = decay(self.mood_valence, self.valence, dt, MOOD_HALF_LIFE)
        self.mood_arousal = decay(self.mood_arousal, self.arousal, dt, MOOD_HALF_LIFE)
        # A self-reported label goes stale; fall back to the circumplex description.
        if now() - self.label_ts > 300:
            self.label = quadrant_label(self.valence, self.arousal)

    def impulse(self, dv: float = 0.0, da: float = 0.0, gain: float = 1.0) -> None:
        self.valence = clamp(self.valence + dv * gain, -1, 1)
        self.arousal = clamp(self.arousal + da * gain, 0, 1)

    def appraise(self, valence: float, arousal: float, label: str | None, gain: float) -> None:
        """Move toward the being's own appraisal of the moment."""
        rate = clamp(0.35 * gain, 0.1, 0.8)
        self.valence = clamp(self.valence + (clamp(valence, -1, 1) - self.valence) * rate, -1, 1)
        self.arousal = clamp(self.arousal + (clamp(arousal, 0, 1) - self.arousal) * rate, 0, 1)
        if label:
            self.label = label.strip().lower()[:32]
            self.label_ts = now()

    def sample(self) -> None:
        t = now()
        if not self.history or t - self.history[-1][0] >= 60:
            self.history.append((round(t, 1), round(self.valence, 3), round(self.arousal, 3)))
            self.history = self.history[-240:]

    def describe(self) -> str:
        return f"{self.label} (valence {self.valence:+.2f}, arousal {self.arousal:.2f}); overall mood lately {quadrant_label(self.mood_valence, self.mood_arousal)}"
