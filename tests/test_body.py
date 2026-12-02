from pathlib import Path

import pytest

from ego.config import Config


@pytest.fixture
def mind(make_mind):
    return make_mind()


async def test_paths_and_zones(mind, cfg):
    p, zone = mind.body.resolve("notes/a.txt")
    assert zone == "sandbox" and p == (cfg.sandbox_dir / "notes/a.txt").resolve()
    assert mind.body.resolve("world/x")[1] == "world"
    assert mind.body.resolve("self/mind/core.py")[1] == "self"
    assert mind.body.resolve("sandbox/../../etc")[1] == "outside"
    assert mind.body.resolve("/etc/hosts")[1] == "outside"


async def test_sandbox_file_and_code_actions(mind, cfg):
    r = await mind.body.execute("write_file", {"path": "hello.txt", "content": "hi there"})
    assert r.ok and (cfg.sandbox_dir / "hello.txt").read_text() == "hi there"
    r = await mind.body.execute("read_file", {"path": "sandbox/hello.txt"})
    assert r.ok and "hi there" in r.detail
    r = await mind.body.execute("run_python", {"code": "print(open('hello.txt').read().upper())"})
    assert r.ok and "HI THERE" in r.detail
    r = await mind.body.execute("read_file", {"path": "self/mind/drives.py"})
    assert r.ok and "Homeostatic drives" in r.detail


async def test_outside_actions_need_approval(mind, cfg, tmp_path):
    target = tmp_path / "outside.txt"
    r = await mind.body.execute("write_file", {"path": str(target), "content": "x"})
    assert r.approval_id and not target.exists()
    r2 = await mind.body.execute("read_file", {"path": "/etc/hostname"})
    assert r2.approval_id
    r3 = await mind.body.execute("fetch_url", {"url": "https://example.com/", "reason": "curious"})
    assert r3.approval_id
    pending = mind.gate.pending()
    assert {a["category"] for a in pending} == {"outside_write", "outside_read", "network"}
    # approving the write executes it
    a = mind.gate.resolve(r.approval_id, "approve")
    res = await mind.body.execute_approved(a)
    assert res.ok and target.read_text() == "x"


async def test_deny_policy(make_mind, cfg):
    cfg.permissions.network = "deny"
    m = make_mind()
    r = await m.body.execute("fetch_url", {"url": "https://example.com/", "reason": "x"})
    assert not r.ok and r.approval_id is None
    assert m.gate.pending() == []


async def test_skills(mind, cfg):
    code = "def run(input: str) -> str:\n    return input[::-1]\n"
    tests = "from skills.reverse import run\nassert run('abc') == 'cba'\n"
    r = await mind.body.execute("create_skill", {"skill": "reverse", "description": "reverse text", "code": code, "tests": tests})
    assert r.ok, r.detail
    r = await mind.body.execute("use_skill", {"skill": "reverse", "input": "stressed"})
    assert r.ok and "desserts" in r.detail
    bad = await mind.body.execute("create_skill", {"skill": "broken", "description": "x", "code": "def run(i): return 1/0", "tests": "from skills.broken import run\nrun('')"})
    assert not bad.ok
    r = await mind.body.execute("use_skill", {"skill": "broken", "input": ""})
    assert not r.ok


async def test_self_modification_flow(make_mind, cfg, tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    (src / "mod.py").write_text("X = 1\n")
    monkeypatch.setattr(Config, "source_dir", property(lambda self: src))
    m = make_mind()
    bad = await m.body.execute("propose_change", {"path": "self/mod.py", "find": "X = 1", "replace": "X = (", "rationale": "r"})
    assert not bad.ok and "compile" in bad.detail
    r = await m.body.execute("propose_change", {"path": "self/mod.py", "find": "X = 1", "replace": "X = 2", "rationale": "more"})
    assert r.approval_id
    a = m.gate.get(r.approval_id)
    assert "+X = 2" in a["detail"] and a["category"] == "self_modify"
    assert (src / "mod.py").read_text() == "X = 1\n"  # nothing happens until approved
    res = await m.body.execute_approved(m.gate.resolve(a["id"], "approve"))
    assert res.ok and (src / "mod.py").read_text() == "X = 2\n"
    assert any(Path(cfg.backups_dir).iterdir())
    assert m.pending_restart


async def test_choose_name(mind):
    r = await mind.body.execute("choose_name", {"new_name": "Wren", "reason": "small and curious"})
    assert r.ok and mind.self_model.name == "Wren"
    assert mind.store.events(kinds=["identity"])


async def test_unanswered_repeat_is_held_back(mind):
    r1 = await mind.body.execute("say", {"text": "Hello there! I'm new here. What can you tell me about yourself?"})
    assert r1.ok
    r2 = await mind.body.execute("say", {"text": "Hello there! I'm new here. What can you tell me about yourself?"})
    assert not r2.ok and "nearly the same" in r2.detail
    r3 = await mind.body.execute("say", {"text": "I found a folder called world; I wonder what it's for."})
    assert r3.ok
