"""The observation window: a local web server exposing the mind to its person.

Security: the server binds to 127.0.0.1 by default. Every API call and the websocket
require a per-run token that is embedded in the page the server itself serves, and the
Host header is checked against loopback names. Together these stop other websites
(cross-site requests, DNS rebinding) from reading the mind or approving requests.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
from pathlib import Path

from aiohttp import WSMsgType, web

from ego.mind.core import Mind
from ego.util import dumps

log = logging.getLogger("ego.server")
STATIC = Path(__file__).with_name("static")
LOOPBACK = {"127.0.0.1", "localhost", "::1", "[::1]"}


def _json(data, status: int = 200) -> web.Response:
    return web.Response(text=dumps(data), status=status, content_type="application/json")


MIND_KEY = web.AppKey("mind", object)
TOKEN_KEY = web.AppKey("token", str)


def create_app(mind: Mind, host: str = "127.0.0.1", port: int = 7777) -> web.Application:
    token = secrets.token_urlsafe(24)
    loopback_only = host in LOOPBACK

    @web.middleware
    async def guard(request: web.Request, handler):
        if loopback_only:
            h = (request.host or "").rsplit(":", 1)[0] if not request.host.startswith("[") else request.host.split("]")[0] + "]"
            if h not in LOOPBACK:
                return web.Response(status=403, text="forbidden host")
        path = request.path
        if path.startswith("/api/") or path == "/ws":
            supplied = request.headers.get("X-Ego-Token") or request.query.get("token", "")
            if not secrets.compare_digest(supplied, token):
                return _json({"error": "unauthorized — reload the page"}, 401)
        resp = await handler(request)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        return resp

    app = web.Application(middlewares=[guard], client_max_size=2 * 1024 * 1024)
    app[MIND_KEY] = mind
    app[TOKEN_KEY] = token
    sockets: set[web.WebSocketResponse] = set()

    # --- page ---------------------------------------------------------------------------
    async def index(request):
        html = (STATIC / "index.html").read_text(encoding="utf-8").replace("{{TOKEN}}", token)
        return web.Response(
            text=html,
            content_type="text/html",
            headers={"Cache-Control": "no-store", "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self' ws: wss:; frame-ancestors 'none'"},
        )

    # --- state & stream -------------------------------------------------------------------
    async def state(request):
        return _json(mind.snapshot())

    async def events(request):
        before = int(request.query.get("before") or 0) or None
        limit = min(500, int(request.query.get("limit") or 120))
        kinds = [k for k in request.query.get("kinds", "").split(",") if k]
        return _json(mind.store.events(before=before, limit=limit, kinds=kinds or None))

    async def event(request):
        eid = int(request.match_info["id"])
        ev = mind.store.event(eid)
        if not ev:
            return _json({"error": "not found"}, 404)
        ev["prompt"] = mind.store.prompt_for(eid)
        return _json(ev)

    # --- conversation ---------------------------------------------------------------------
    async def messages(request):
        before = int(request.query.get("before") or 0) or None
        return _json(mind.store.messages(limit=min(200, int(request.query.get("limit") or 80)), before=before))

    async def post_message(request):
        body = await request.json()
        text = str(body.get("text", "")).strip()
        if not text:
            return _json({"error": "empty"}, 400)
        msg = await mind.receive_message(text[:8000])
        return _json(msg)

    # --- memory -----------------------------------------------------------------------------
    async def memories(request):
        q = request.query.get("q", "").strip()
        kind = request.query.get("kind", "").strip()
        rows = await mind.memory.search(q, kind, limit=min(300, int(request.query.get("limit") or 80)), include_faded=request.query.get("faded") == "1")
        return _json(rows)

    async def memory(request):
        m = mind.memory.get(int(request.match_info["id"]))
        return _json(m) if m else _json({"error": "not found"}, 404)

    async def graph(request):
        return _json(mind.memory.graph(limit=min(400, int(request.query.get("limit") or 220))))

    # --- agenda, self, approvals --------------------------------------------------------------
    async def goals(request):
        return _json({
            "active": mind.agenda.goals(("active",)),
            "paused": mind.agenda.goals(("paused",)),
            "done": mind.agenda.goals(("completed", "abandoned"), limit=40),
            "questions": mind.agenda.questions("open"),
            "answered": mind.agenda.questions("answered", limit=30),
        })

    async def self_history(request):
        rows = mind.store.query("SELECT id, ts, self_json, reason, continuity FROM self_history ORDER BY id DESC LIMIT 60")
        for r in rows:
            r["self"] = json.loads(r.pop("self_json"))
        return _json(rows)

    async def trait_history(request):
        rows = mind.store.query("SELECT ts, traits FROM trait_history ORDER BY ts ASC")
        return _json([{"ts": r["ts"], **json.loads(r["traits"])} for r in rows][-500:])

    async def approvals(request):
        return _json({"pending": mind.gate.pending(), "recent": mind.gate.recent()})

    async def decide(request):
        aid = int(request.match_info["id"])
        body = await request.json()
        try:
            a = mind.gate.resolve(aid, str(body.get("decision", "")))
        except ValueError as exc:
            return _json({"error": str(exc)}, 400)
        mind._poll_external()  # act on it immediately
        return _json(a)

    async def usage(request):
        rows = mind.store.query(
            "SELECT CAST(ts/3600 AS INTEGER)*3600 AS hour, COUNT(*) AS calls, SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens "
            "FROM llm_usage WHERE ts > strftime('%s','now') - 86400*2 GROUP BY hour ORDER BY hour"
        )
        return _json(rows)

    # --- files (read-only view for the person) ---------------------------------------------------
    async def files(request):
        p, zone = mind.body.resolve(request.query.get("path", "sandbox/"))
        if zone not in ("sandbox", "world", "self"):
            return _json({"error": "only sandbox/, world/ and self/ can be browsed here"}, 403)
        if not p.exists():
            return _json({"error": "not found"}, 404)
        if p.is_dir():
            items = []
            for e in sorted(p.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower())):
                if e.name in (".runs", ".tmp", "__pycache__"):
                    continue
                st = e.stat()
                items.append({"name": e.name, "dir": e.is_dir(), "size": st.st_size, "mtime": st.st_mtime, "path": mind.body.display(e)})
            return _json({"path": mind.body.display(p), "dir": True, "items": items})
        raw = p.read_bytes()[:300_000]
        binary = b"\x00" in raw[:4096]
        return _json({"path": mind.body.display(p), "dir": False, "binary": binary, "size": p.stat().st_size, "content": "" if binary else raw.decode("utf-8", "replace")})

    # --- control ---------------------------------------------------------------------------------
    async def control(request):
        body = await request.json()
        action = body.get("action")
        if action == "pause":
            mind.pause()
        elif action == "resume":
            mind.resume()
        elif action == "sleep":
            mind.request_sleep(float(body.get("minutes", 30)) * 60, "the person asked me to rest")
        elif action == "wake":
            mind.wake("woken by the person")
        elif action == "reflect":
            mind.request_reflection("the person asked me to reflect")
        elif action == "restart":
            mind.restart_now = True
        else:
            return _json({"error": "unknown action"}, 400)
        mind.publish_state_soon()
        return _json({"ok": True, "mode": mind.mode})

    # --- live socket --------------------------------------------------------------------------------
    async def ws(request):
        sock = web.WebSocketResponse(heartbeat=25)
        await sock.prepare(request)
        sockets.add(sock)
        q = mind.subscribe()
        mind.set_observers(len(sockets))
        await sock.send_str(dumps({"type": "hello", "data": mind.snapshot()}))

        async def pump():
            while True:
                msg = await q.get()
                await sock.send_str(dumps(msg))

        pumper = asyncio.create_task(pump())
        try:
            async for m in sock:
                if m.type == WSMsgType.TEXT and m.data == "ping":
                    await sock.send_str('{"type":"pong"}')
                elif m.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                    break
        finally:
            pumper.cancel()
            mind.unsubscribe(q)
            sockets.discard(sock)
            mind.set_observers(len(sockets))
        return sock

    async def on_shutdown(app):
        for s in list(sockets):
            await s.close()

    app.on_shutdown.append(on_shutdown)
    app.router.add_get("/", index)
    app.router.add_static("/static/", STATIC, show_index=False)
    app.router.add_get("/api/state", state)
    app.router.add_get("/api/events", events)
    app.router.add_get("/api/event/{id}", event)
    app.router.add_get("/api/messages", messages)
    app.router.add_post("/api/messages", post_message)
    app.router.add_get("/api/memories", memories)
    app.router.add_get("/api/memory/{id}", memory)
    app.router.add_get("/api/graph", graph)
    app.router.add_get("/api/goals", goals)
    app.router.add_get("/api/self/history", self_history)
    app.router.add_get("/api/traits/history", trait_history)
    app.router.add_get("/api/approvals", approvals)
    app.router.add_post("/api/approvals/{id}", decide)
    app.router.add_get("/api/usage", usage)
    app.router.add_get("/api/files", files)
    app.router.add_post("/api/control", control)
    app.router.add_get("/ws", ws)
    return app
