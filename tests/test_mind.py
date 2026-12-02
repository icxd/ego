import asyncio


async def _settle(mind, cond, timeout=8.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if cond():
            return True
        await asyncio.sleep(0.05)
    return False


async def test_genesis_thought_and_conversation(make_mind, fake):
    fake.queue = [{"name": "look_around"}]
    mind = make_mind()
    await mind.start()
    try:
        assert await _settle(mind, lambda: mind.store.scalar("SELECT COUNT(*) FROM events WHERE kind='thought'") >= 1)
        assert await _settle(mind, lambda: mind.store.scalar("SELECT COUNT(*) FROM events WHERE kind='result'") >= 1)
        genesis = mind.store.events(kinds=["genesis"])
        assert genesis and "temperament" in genesis[0]["data"]

        await mind.receive_message("hello, who are you?")
        assert await _settle(mind, lambda: any(m["role"] == "being" for m in mind.store.messages()))
        reply = [m for m in mind.store.messages() if m["role"] == "being"][-1]
        assert reply["solicited"] == 1 and reply["event_id"]
        # the prompt that produced the reply is inspectable
        assert mind.store.prompt_for(reply["event_id"])["prompt"].count("hello, who are you?") >= 1
        # memories were formed and the message marked processed
        assert mind.store.scalar("SELECT COUNT(*) FROM memories WHERE source='conversation'") >= 2
        assert not mind.store.unprocessed_user_messages()
    finally:
        await mind.stop()


async def test_unsolicited_speech_is_rate_limited(make_mind, fake, cfg):
    cfg.mind.max_unanswered_messages = 2
    mind = make_mind()
    await mind.start()
    try:
        for _ in range(3):
            await mind.body.execute("say", {"text": "are you there?"})
        being = [m for m in mind.store.messages() if m["role"] == "being"]
        assert len(being) == 2 and all(m["solicited"] == 0 for m in being)
    finally:
        await mind.stop()


async def test_reflection_changes_self_traits_goals(make_mind, fake):
    mind = make_mind()
    await mind.start()
    try:
        for i in range(4):
            await mind.memory.add("episodic", f"I tried experiment {i} and it worked", importance=0.7)
        openness = mind.personality.traits["openness"]
        mind.request_reflection("test")
        assert await _settle(mind, lambda: mind.store.events(kinds=["reflection"]))
        assert mind.self_model.narrative.startswith("I am a young mind")
        assert mind.personality.traits["openness"] > openness
        assert any("memory system" in g["description"] for g in mind.agenda.goals())
        assert mind.store.query("SELECT * FROM memories WHERE kind='reflection'")
        assert mind.store.scalar("SELECT COUNT(*) FROM self_history") >= 2
        assert mind.last_reflection > 0 and mind.drives.levels["coherence"] < 0.5
    finally:
        await mind.stop()


async def test_sleep_consolidates_and_dreams(make_mind, fake, cfg):
    cfg.mind.sleep_cycle_seconds = 0.1
    mind = make_mind()
    await mind.start()
    try:
        for i in range(6):
            await mind.memory.add("episodic", f"episode {i}: I looked at a file", importance=0.4)
        mind.rng.seed(0)
        mind.request_sleep(3600, "test")
        assert await _settle(mind, lambda: mind.store.events(kinds=["consolidation"]))
        assert await _settle(mind, lambda: mind.store.events(kinds=["dream"]), timeout=10)
        assert mind.store.query("SELECT * FROM memories WHERE kind='gist'")
        await mind.receive_message("wake up!")
        assert await _settle(mind, lambda: mind.mode == "awake")
    finally:
        await mind.stop()


async def test_state_persists_across_restarts(make_mind, fake, cfg):
    m1 = make_mind()
    await m1.start()
    await m1.revise_self({"name": "Wren"}, "test")
    await m1.memory.add("semantic", "The person likes tea", importance=0.8)
    traits = dict(m1.personality.traits)
    await m1.stop()

    m2 = make_mind()
    await m2.start()
    try:
        assert m2.self_model.name == "Wren"
        assert m2.personality.traits == traits
        hits = await m2.memory.retrieve("what does the person like to drink? tea", k=3)
        assert any("tea" in h["content"] for h in hits)
        assert m2.store.events(kinds=["wake"])
    finally:
        await m2.stop()


async def test_approval_decision_becomes_perception(make_mind, fake, cfg, tmp_path):
    mind = make_mind()
    await mind.start()
    try:
        r = await mind.body.execute("write_file", {"path": str(tmp_path / "o.txt"), "content": "hello"})
        mind.gate.resolve(r.approval_id, "deny")
        assert await _settle(mind, lambda: mind.store.events(kinds=["approval_result"]))
        assert (tmp_path / "o.txt").exists() is False
        assert any("declined" in m["content"] for m in mind.store.query("SELECT content FROM memories"))
    finally:
        await mind.stop()


async def test_stale_outcomes_lose_salience(make_mind):
    from ego.actions.registry import ActionResult

    mind = make_mind()
    detail = "Local time: Wednesday. You run on Linux with 4 cores. The world folder is empty."
    mind.drives.levels["curiosity"] = 0.8
    await mind._handle_result("look_around", {}, ActionResult(True, "looked around", detail, salience=0.6, satisfies={"curiosity": 0.3}), "", None)
    after_first = mind.drives.levels["curiosity"]
    first = next(p for p in mind.percepts if p.kind == "action_result")
    await mind._handle_result("look_around", {}, ActionResult(True, "looked around", detail, salience=0.6, satisfies={"curiosity": 0.3}), "", None)
    second = [p for p in mind.percepts if p.kind == "action_result" and p is not first][-1]
    assert second.content.startswith("Same outcome") and second.salience < first.salience * 0.5
    assert after_first - mind.drives.levels["curiosity"] < 0.8 - after_first  # repeated outcome satisfies far less


async def test_repeated_action_is_inhibited(make_mind, fake):
    fake.queue = [{"name": "look_around"}, {"name": "look_around"}, {"name": "look_around"}]
    fake.fixed_thought = "I should look around this place again."
    mind = make_mind()
    await mind.start()
    try:
        assert await _settle(mind, lambda: any("held back" in e["content"] for e in mind.store.events(kinds=["result"])), timeout=10)
    finally:
        await mind.stop()


async def test_unanswered_message_keeps_social_pressure(make_mind):
    from ego.util import now

    mind = make_mind()
    msg = mind.store.add_message("user", "Are you there?")
    mind.store.mark_message_processed(msg["id"])
    kinds = [c.kind for c in await mind.gather(now())]
    assert "unreplied" in kinds
    await mind.body.execute("say", {"text": "Yes, I'm here."})
    kinds = [c.kind for c in await mind.gather(now())]
    assert "unreplied" not in kinds
