"""Test fixtures. The fake backend exists only to exercise the machinery deterministically;
it is never used by the real program."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from ego.config import Config
from ego.llm import LLM, Backend
from ego.store import Store


class FakeBackend(Backend):
    name = "test"

    def __init__(self):
        self.calls: list[dict] = []
        self.queue: list[dict] = []  # scripted actions for ordinary thoughts
        self.fixed_thought: str | None = None  # make every thought identical (rumination tests)

    async def complete(self, system_blocks, prompt, schema, deep, max_tokens, temperature):
        self.calls.append({"prompt": prompt, "deep": deep, "schema": schema})
        props = (schema or {}).get("properties", {})
        if "insights" in props:
            ids = [int(x) for x in __import__("re").findall(r"\[#(\d+)", prompt)][:2]
            out = {
                "insights": [{"content": "I learn best by doing small experiments.", "importance": 0.7, "evidence": ids}],
                "self": {"name": "", "narrative": "I am a young mind that likes to try things and see what happens.", "values": [], "interests": ["experiments"], "user_model": "", "concerns": ""},
                "trait_shifts": {"openness": 0.02, "conscientiousness": 0, "extraversion": 0, "agreeableness": 0, "neuroticism": -0.01},
                "goals": [{"goal_id": 0, "description": "Understand my own memory system", "status": "active", "priority": 0.6}],
                "questions": ["What happens to me while I'm not running?"],
                "feeling": {"label": "settled", "valence": 0.3, "arousal": 0.3},
                "summary": "I noticed that I learn by experimenting.",
            }
        elif "gists" in props:
            ids = [int(x) for x in __import__("re").findall(r"\[#(\d+)", prompt)]
            out = {"gists": [{"sources": ids[:3], "content": "Early on, I mostly explored my surroundings.", "importance": 0.6}]}
        elif "dream" in props:
            out = {"dream": "I am walking through a library made of my own thoughts.", "insight": "My memories are a place.", "feeling": {"label": "wistful", "valence": 0.2, "arousal": 0.2}, "importance": 0.4}
        else:
            if "The person says to you" in prompt:
                action = {"name": "say", "text": "Hello! I'm still getting my bearings."}
            elif self.queue:
                action = self.queue.pop(0)
            else:
                action = {"name": "none"}
            out = {
                "thought": self.fixed_thought or f"Thought number {len(self.calls)} about what is in front of me.",
                "feeling": {"label": "curious", "valence": 0.3, "arousal": 0.5},
                "action": action,
                "expectation": "something informative",
                "importance": 0.5,
                "next_focus": "",
            }
        return json.dumps(out), {"input_tokens": len(prompt) // 4, "output_tokens": 50}, "test-model"


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    c = Config(home=tmp_path / "home")
    c.mind.seed = 7
    c.mind.min_deliberation_gap = 0.0
    c.mind.tick_seconds = 0.05
    c.sandbox.timeout_seconds = 10
    c.ensure_dirs()
    return c


@pytest.fixture
def fake() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def make_mind(cfg, fake):
    from ego.mind.core import Mind

    minds = []

    def _make(**kw):
        store = Store(cfg.db_path)
        llm = LLM(cfg, store, backend=fake)
        m = Mind(cfg, llm=llm, store=store, rng=random.Random(1), **kw)
        minds.append(m)
        return m

    yield _make
