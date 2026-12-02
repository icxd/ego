from aiohttp.test_utils import TestClient, TestServer

from ego.server import TOKEN_KEY, create_app


async def _client(mind):
    app = create_app(mind)
    client = TestClient(TestServer(app, host="127.0.0.1"))
    await client.start_server()
    return app, client


async def test_token_and_host_guard(make_mind):
    mind = make_mind()
    await mind.start()
    app, client = await _client(mind)
    try:
        r = await client.get("/")
        assert r.status == 200 and app[TOKEN_KEY] in await r.text()
        assert (await client.get("/api/state")).status == 401
        assert (await client.get("/api/state", headers={"X-Ego-Token": "wrong"})).status == 401
        r = await client.get("/api/state", headers={"X-Ego-Token": app[TOKEN_KEY], "Host": "evil.example:7777"})
        assert r.status == 403  # DNS-rebinding protection
        r = await client.get("/api/state", headers={"X-Ego-Token": app[TOKEN_KEY]})
        assert r.status == 200 and "drives" in await r.json()
    finally:
        await client.close()
        await mind.stop()


async def test_message_and_approval_endpoints(make_mind, tmp_path):
    mind = make_mind()
    await mind.start()
    app, client = await _client(mind)
    h = {"X-Ego-Token": app[TOKEN_KEY]}
    try:
        r = await client.post("/api/messages", json={"text": "hi there"}, headers=h)
        assert r.status == 200
        msgs = await (await client.get("/api/messages", headers=h)).json()
        assert msgs[-1]["content"] == "hi there" or any(m["content"] == "hi there" for m in msgs)

        res = await mind.body.execute("write_file", {"path": str(tmp_path / "f.txt"), "content": "z"})
        pend = await (await client.get("/api/approvals", headers=h)).json()
        assert pend["pending"][0]["id"] == res.approval_id
        r = await client.post(f"/api/approvals/{res.approval_id}", json={"decision": "approve"}, headers=h)
        assert (await r.json())["status"] == "approved"

        files = await (await client.get("/api/files?path=sandbox/", headers=h)).json()
        assert files["dir"] is True
        r = await client.get("/api/files?path=/etc", headers=h)
        assert r.status == 403
        for path in ("/api/goals", "/api/graph", "/api/memories?q=hi", "/api/events", "/api/self/history", "/api/traits/history", "/api/usage"):
            assert (await client.get(path, headers=h)).status == 200, path
    finally:
        await client.close()
        await mind.stop()
