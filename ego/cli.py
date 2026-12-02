"""Command line: `ego run`, `ego status`, `ego tail`, `ego say`, `ego approve`…"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import sys
import textwrap
import time
import webbrowser
from datetime import datetime

from ego import __version__
from ego.config import load_config, write_default_config
from ego.util import ago, human_duration

KIND_MARK = {
    "thought": "·",
    "heard": "»",
    "result": "→",
    "reflection": "◆",
    "dream": "☾",
    "consolidation": "≈",
    "sleep": "z",
    "wake": "☼",
    "identity": "◎",
    "goal": "◇",
    "skill": "✦",
    "approval_request": "?",
    "approval_result": "!",
    "error": "×",
    "genesis": "✺",
}


def _cfg(args):
    cfg = load_config(args.home)
    if getattr(args, "backend", None):
        cfg.llm.backend = args.backend
    if getattr(args, "model", None):
        cfg.llm.model = args.model
    if getattr(args, "base_url", None):
        cfg.llm.base_url = args.base_url
    if getattr(args, "port", None):
        cfg.server.port = args.port
    return cfg


def cmd_init(args) -> None:
    cfg = load_config(args.home)
    cfg.ensure_dirs()
    created = write_default_config(cfg)
    print(("Created " if created else "Already exists: ") + str(cfg.config_path))
    print(f"Home: {cfg.home}\n  sandbox: {cfg.sandbox_dir}\n  world (drop files here for it): {cfg.world_dir}")


def cmd_run(args) -> None:
    cfg = _cfg(args)
    cfg.ensure_dirs()
    write_default_config(cfg)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    restart = asyncio.run(_run(cfg, args))
    if restart:
        print("Restarting to load changes…", flush=True)
        os.execv(sys.executable, [sys.executable, "-m", "ego", *sys.argv[1:]])


def _lock_home(cfg):
    """One process per being: hold an exclusive lock on <home>/.lock for the life of the process."""
    f = open(cfg.home / ".lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f  # keep the handle open; the lock is released when the process exits


async def _run(cfg, args) -> bool:
    from aiohttp import web

    from ego.llm import LLMError
    from ego.mind.core import Mind
    from ego.server import create_app

    lock = _lock_home(cfg)
    if lock is None:
        print(f"error: the being at {cfg.home} is already running in another process.", file=sys.stderr)
        return False
    try:
        mind = Mind(cfg)
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return False
    app = create_app(mind, cfg.server.host, cfg.server.port)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, cfg.server.host, cfg.server.port)
    try:
        await site.start()  # bind before waking it, so a failed launch leaves no trace in its life
    except OSError as exc:
        print(f"error: cannot listen on {cfg.server.host}:{cfg.server.port} ({exc}). Use --port.", file=sys.stderr)
        await runner.cleanup()
        return False
    await mind.start()
    url = f"http://{'localhost' if cfg.server.host in ('127.0.0.1', '::1') else cfg.server.host}:{cfg.server.port}/"
    name = mind.self_model.name or "a nameless being"
    print(f"ego {__version__} — {name}, {human_duration(mind.snapshot()['age'])} old")
    print(f"  thinking with: {mind.llm.description['backend']} / {mind.llm.description['model']}")
    print(f"  home: {cfg.home}")
    print(f"  window: {url}")
    print("  Ctrl+C to let it go dormant (its state is kept).")
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):
            pass

    last_id = mind.store.scalar("SELECT COALESCE(MAX(id),0) FROM events") or 0
    try:
        while not stop.is_set() and not mind.restart_now:
            try:
                await asyncio.wait_for(stop.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                pass
            if args.quiet:
                continue
            for ev in mind.store.events_after(last_id):
                last_id = ev["id"]
                _print_event(ev)
    except KeyboardInterrupt:
        pass
    busy = mind._busy is not None and not mind._busy.done()
    print("\nGoing dormant" + (" (letting the current thought finish)…" if busy else "…"), flush=True)
    restart = mind.restart_now
    await mind.stop()
    await runner.cleanup()
    return restart


def _print_event(ev: dict) -> None:
    mark = KIND_MARK.get(ev["kind"], "-")
    stamp = datetime.fromtimestamp(ev["ts"]).strftime("%H:%M:%S")
    text = ev["content"].replace("\n", " ")
    data = ev.get("data") or {}
    if ev["kind"] == "thought":
        act = (data.get("action") or {}).get("name")
        if act and act != "none":
            text += f"  [{act}]"
    wrapped = textwrap.fill(text, width=100, initial_indent=f"{stamp} {mark} ", subsequent_indent=" " * 11)
    print(wrapped, flush=True)


def _store(args):
    from ego.store import Store

    cfg = load_config(args.home)
    if not cfg.db_path.exists():
        print(f"No being lives at {cfg.home} yet. Start one with: ego run", file=sys.stderr)
        sys.exit(1)
    return cfg, Store(cfg.db_path)


def cmd_status(args) -> None:
    cfg, store = _store(args)
    st = store.get_meta("state") or {}
    self_ = st.get("self", {})
    affect = st.get("affect", {})
    drives = st.get("drives", {})
    mem = store.query("SELECT kind, COUNT(*) AS n FROM memories WHERE faded=0 GROUP BY kind")
    pending = store.scalar("SELECT COUNT(*) FROM approvals WHERE status='pending'")
    print(f"{self_.get('name') or '(unnamed)'} — born {ago(self_.get('born'))}, last seen {ago(st.get('last_seen'))}")
    print(f"  mood: {affect.get('label')} (valence {affect.get('valence', 0):+.2f}, arousal {affect.get('arousal', 0):.2f})")
    print(f"  energy {drives.get('energy', 0):.2f}; drives " + ", ".join(f"{k} {v:.2f}" for k, v in drives.get("levels", {}).items()))
    print("  traits: " + ", ".join(f"{k} {v:.2f}" for k, v in st.get("personality", {}).get("traits", {}).items()))
    print("  memories: " + (", ".join(f"{r['kind']} {r['n']}" for r in mem) or "none"))
    print(f"  moments of thought: {st.get('cycle', 0)}; pending approvals: {pending}")
    if self_.get("narrative"):
        print("\n" + textwrap.fill(self_["narrative"], 100, initial_indent="  ", subsequent_indent="  "))


def cmd_tail(args) -> None:
    _, store = _store(args)
    evs = store.events(limit=args.n)
    for ev in evs:
        _print_event(ev)
    if not args.follow:
        return
    last = evs[-1]["id"] if evs else 0
    try:
        while True:
            time.sleep(1)
            for ev in store.events_after(last):
                last = ev["id"]
                _print_event(ev)
    except KeyboardInterrupt:
        pass


def cmd_say(args) -> None:
    _, store = _store(args)
    store.add_message("user", " ".join(args.text), processed=False)
    print("Said. (It will hear you when it is running.)")


def cmd_approvals(args) -> None:
    _, store = _store(args)
    rows = store.query("SELECT * FROM approvals WHERE status='pending' ORDER BY id")
    if not rows:
        print("No pending requests.")
    for r in rows:
        print(f"#{r['id']} [{r['category']}] {r['summary']}\n   reason: {r['reason']}")
        if r["detail"] and args.verbose:
            print(textwrap.indent(r["detail"][:3000], "   | "))


def cmd_decide(args, decision: str) -> None:
    cfg, store = _store(args)
    from ego.actions.permissions import PermissionGate

    gate = PermissionGate(cfg, store)
    try:
        a = gate.resolve(args.id, decision)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
    print(f"#{a['id']} {a['status']}: {a['summary']}")


def cmd_inspect(args) -> None:
    _, store = _store(args)
    ev = store.event(args.id)
    if not ev:
        print("No such event.")
        return
    print(json.dumps(ev, indent=2, ensure_ascii=False, default=str))
    p = store.prompt_for(args.id)
    if p and args.prompt:
        print("\n=== SYSTEM ===\n" + p["system"] + "\n\n=== PROMPT ===\n" + p["prompt"] + "\n\n=== RESPONSE ===\n" + p["response"])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ego", description="An experimental autonomous digital being.")
    ap.add_argument("--home", help="where the being lives (default: $EGO_HOME or ~/.ego)")
    ap.add_argument("--version", action="version", version=f"ego {__version__}")
    sub = ap.add_subparsers(dest="cmd")

    r = sub.add_parser("run", help="wake the being and open its window")
    r.add_argument("--backend", choices=["ollama", "anthropic", "openai"])
    r.add_argument("--model")
    r.add_argument("--base-url", dest="base_url")
    r.add_argument("--port", type=int)
    r.add_argument("--no-browser", action="store_true")
    r.add_argument("--quiet", action="store_true", help="don't print the stream of thought to the terminal")
    r.add_argument("-v", "--verbose", action="store_true")

    sub.add_parser("init", help="create the home directory and a config file")
    sub.add_parser("status", help="a short summary of the being's state")
    t = sub.add_parser("tail", help="print the stream of thought")
    t.add_argument("-n", type=int, default=30)
    t.add_argument("-f", "--follow", action="store_true")
    s = sub.add_parser("say", help="say something to it (delivered when it runs)")
    s.add_argument("text", nargs="+")
    a = sub.add_parser("approvals", help="list pending approval requests")
    a.add_argument("-v", "--verbose", action="store_true")
    for name in ("approve", "deny", "always"):
        p = sub.add_parser(name, help={"approve": "allow a pending request once", "deny": "decline a pending request", "always": "allow a network request and always allow that site"}[name])
        p.add_argument("id", type=int)
    i = sub.add_parser("inspect", help="show an event with everything the mind saw")
    i.add_argument("id", type=int)
    i.add_argument("--prompt", action="store_true", help="include the full prompt and response")

    args = ap.parse_args(argv)
    if args.cmd in (None, "run"):
        if args.cmd is None:
            args = ap.parse_args((argv if argv is not None else sys.argv[1:]) + ["run"])
        cmd_run(args)
    elif args.cmd == "init":
        cmd_init(args)
    elif args.cmd == "status":
        cmd_status(args)
    elif args.cmd == "tail":
        cmd_tail(args)
    elif args.cmd == "say":
        cmd_say(args)
    elif args.cmd == "approvals":
        cmd_approvals(args)
    elif args.cmd in ("approve", "deny", "always"):
        cmd_decide(args, "approve" if args.cmd == "approve" else args.cmd)
    elif args.cmd == "inspect":
        cmd_inspect(args)
