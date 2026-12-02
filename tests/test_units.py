import random

import numpy as np
import pytest

from ego.actions.registry import action_schema, normalize_action
from ego.embed import Embedder, HashEmbedder
from ego.mind.affect import Affect
from ego.mind.agenda import Agenda
from ego.mind.memory import Memory
from ego.mind.personality import Personality
from ego.mind.workspace import Attention, Candidate
from ego.store import Store
from ego.util import extract_json


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('<think>hmm {"x":2}</think>\n```json\n{"a": [1,2,],}\n```') == {"a": [1, 2]}
    assert extract_json('Sure! Here you go: {"t": "a } brace"} trailing') == {"t": "a } brace"}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_hash_embedder_similarity():
    e = HashEmbedder()
    a, b, c = e.embed_one("the cat sat on the warm mat"), e.embed_one("a cat sitting on a mat"), e.embed_one("quantum chromodynamics lecture")
    assert float(np.dot(a, b)) > float(np.dot(a, c))
    assert abs(float(np.linalg.norm(a)) - 1) < 1e-5


def test_normalize_action():
    assert normalize_action({"name": "say", "text": "hi"}) == ("say", {"text": "hi"}, None)
    assert normalize_action(None)[0] == "none"
    name, args, err = normalize_action({"name": "set_goal", "description": "x", "priority": "0.7"})
    assert name == "set_goal" and args["priority"] == 0.7 and args["parent_id"] == 0 and err is None
    assert normalize_action({"name": "explode"})[2]
    # nested args form is accepted too
    assert normalize_action({"name": "recall", "args": {"query": "q"}})[1] == {"query": "q"}
    schema = action_schema()
    assert len(schema["anyOf"]) >= 20
    assert all(v["additionalProperties"] is False for v in schema["anyOf"])


def test_personality_is_causal_and_bounded():
    p = Personality.born(seed=3)
    rate_before = p.curiosity_rate
    for _ in range(100):
        p.nudge("openness", 0.5, "test")
    assert p.traits["openness"] <= 0.98
    assert p.curiosity_rate > rate_before
    shifted = p.reflective_shift({"neuroticism": 0.9}, "test")
    assert abs(shifted["neuroticism"]) <= 0.05 + 1e-9
    assert "By temperament" in p.describe()


def test_affect_relaxes_to_baseline():
    a = Affect(valence=0.9, arousal=0.9)
    a.tick(3600, 0.1, 0.3, asleep=False)
    assert abs(a.valence - 0.1) < 0.05 and abs(a.arousal - 0.3) < 0.05


def test_attention_habituation_and_urgency():
    att = Attention(random.Random(0))
    p = Personality.born(seed=1)
    c1 = Candidate("memory", "memory", "x", 0.6, key="m")
    c2 = Candidate("perception", "user_message", "hi", 0.5, key="u", urgent=True)
    ranked = att.compete([c1, c2], p, 0.0, 0.4)
    assert ranked[0].key == "u"
    att.habituate("m", 1.0)
    ranked = att.compete([Candidate("memory", "memory", "x", 0.6, key="m"), Candidate("goal", "goal", "g", 0.6, key="g")], p, 0.0, 0.4)
    assert ranked[0].key == "g"


async def test_memory_retrieval_association_and_forgetting(cfg):
    store = Store(cfg.db_path)
    mem = Memory(store, Embedder(cfg))
    await mem.load()
    a = await mem.add("episodic", "I read about octopus cognition and distributed nervous systems", importance=0.8)
    b = await mem.add("episodic", "I wrote a python function that sorts a list", importance=0.2)
    c = await mem.add("semantic", "Octopuses have neurons in their arms", importance=0.6)
    hits = await mem.retrieve("octopus nervous system", k=2)
    assert {h["id"] for h in hits} == {a, c}
    assert await mem.novelty("octopus cognition and distributed nervous systems") < 0.3
    assert await mem.novelty("medieval tax law in flanders") > 0.6
    mem.hebbian([a, b])
    assert any(n["id"] == b for n in mem.neighbors(a))
    mem.spread([a], 1.0)
    assert mem.activation.get(b, 0) > 0
    faded = mem.decay(86400 * 60)
    assert faded >= 1  # the unimportant episode faded
    assert b not in mem.ids and a in mem.ids


def test_agenda(cfg):
    ag = Agenda(Store(cfg.db_path))
    g = ag.add_goal("learn to write haiku", 0.7)
    assert ag.add_goal("Learn to write haiku")["id"] == g["id"]  # de-duplicated
    ag.update_goal(g["id"], status="completed", note="done")
    assert ag.goal(g["id"])["progress"] == 1.0
    for i in range(10):
        ag.add_goal(f"goal {i}", 0.1 * i)
    assert len(ag.goals()) <= 7
    q = ag.add_question("why is the sky blue?")
    ag.resolve_question(q["id"], "Rayleigh scattering")
    assert ag.questions("answered")[0]["answer"] == "Rayleigh scattering"
