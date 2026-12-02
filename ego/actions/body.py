"""Action handlers: what happens when the being decides to do something."""

from __future__ import annotations

import difflib
import html
import html.parser
import os
import platform
import re
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import aiohttp
import numpy as np

from ego.actions.registry import ActionResult
from ego.util import ago, now, truncate

if TYPE_CHECKING:  # pragma: no cover
    from ego.mind.core import Mind

SKILL_NAME = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
TEXT_LIMIT = 9000
HIDDEN = {".runs", ".tmp", "__pycache__"}


class PathError(Exception):
    pass


class Body:
    def __init__(self, mind: "Mind"):
        self.mind = mind
        self.cfg = mind.cfg

    # ===================================================================================
    # dispatch
    # ===================================================================================
    async def execute(self, name: str, args: dict) -> ActionResult:
        handler = getattr(self, f"do_{name}", None)
        if handler is None:
            return ActionResult(False, f"unknown action {name}", f"There is no action called '{name}'.", salience=0.5)
        try:
            return await handler(**args)
        except PathError as exc:
            return ActionResult(False, str(exc), str(exc), salience=0.55, remember=False)
        except Exception as exc:  # a failed action is an experience, not a crash
            return ActionResult(False, f"{name} failed: {exc}", f"The action {name} failed with an error: {exc!r}", salience=0.6)

    async def execute_approved(self, approval: dict) -> ActionResult:
        action, args = approval["action"], approval["args"]
        try:
            if action == "fetch_url":
                return await self._fetch(args["url"], approved=True)
            if action == "write_file":
                return self._write(Path(args["_resolved"]), args["content"], args["path"])
            if action == "read_file":
                return await self._read(Path(args["_resolved"]), args["path"])
            if action == "list_dir":
                return self._list(Path(args["_resolved"]), args["path"])
            if action == "propose_change":
                return self._apply_change(args)
        except Exception as exc:
            return ActionResult(False, f"approved {action} failed: {exc}", f"The approved {action} failed: {exc!r}", salience=0.7)
        return ActionResult(False, f"cannot execute {action}", f"No executor for approved action {action}.")

    # ===================================================================================
    # paths
    # ===================================================================================
    def resolve(self, raw: str) -> tuple[Path, str]:
        """Map a path the being uses to a real path and a zone: sandbox | world | self | readable | outside."""
        raw = (raw or "").strip() or "sandbox/"
        roots = {"sandbox": self.cfg.sandbox_dir, "world": self.cfg.world_dir, "self": self.cfg.source_dir}
        expanded = os.path.expanduser(raw)
        if os.path.isabs(expanded):
            p = Path(expanded).resolve()
        else:
            head, _, rest = raw.replace("\\", "/").partition("/")
            if head in roots:
                p = (roots[head] / rest).resolve()
            else:
                p = (self.cfg.sandbox_dir / raw).resolve()
        for zone in ("sandbox", "world", "self"):
            root = roots[zone].resolve()
            if p == root or root in p.parents:
                return p, zone
        for extra in self.cfg.permissions.readable_paths:
            r = Path(os.path.expanduser(extra)).resolve()
            if p == r or r in p.parents:
                return p, "readable"
        return p, "outside"

    def display(self, p: Path) -> str:
        for zone, root in (("sandbox", self.cfg.sandbox_dir), ("world", self.cfg.world_dir), ("self", self.cfg.source_dir)):
            root = root.resolve()
            if p == root:
                return zone + "/"
            if root in p.parents:
                return f"{zone}/{p.relative_to(root).as_posix()}"
        return str(p)

    def _gate(self, category: str, action: str, args: dict, reason: str, summary: str, detail: str = "") -> ActionResult:
        gate = self.mind.gate
        if gate.policy(category) == "deny":
            return ActionResult(
                False,
                f"{action} refused by policy",
                f"That ({summary}) is outside what you are permitted to do; the person has set this category to always deny.",
                salience=0.6,
            )
        req = gate.request(category, action, args, reason, summary, detail)
        self.mind.on_approval_requested(req)
        return ActionResult(
            True,
            f"asked permission (#{req['id']}): {summary}",
            f"Your request #{req['id']} ({summary}) is waiting for the person's approval. You'll perceive their decision when it comes. Meanwhile, carry on with something else.",
            salience=0.45,
            approval_id=req["id"],
            importance=0.4,
        )

    # ===================================================================================
    # inner actions
    # ===================================================================================
    async def do_none(self) -> ActionResult:
        return ActionResult(True, "", "", remember=False, salience=0.0)

    async def do_say(self, text: str) -> ActionResult:
        m = self.mind
        text = (text or "").strip()
        if not text:
            return ActionResult(False, "said nothing", "You meant to speak but had nothing to say.", remember=False)
        unanswered = m.unanswered_count()
        replying = m.has_unreplied_user_message()
        if not replying and unanswered >= self.cfg.mind.max_unanswered_messages:
            return ActionResult(
                False,
                "held back from speaking",
                f"You held back: you have already said {unanswered} things since they last replied. "
                "They may be busy or away. Consider journaling the thought, or wait until they respond.",
                salience=0.5,
                importance=0.3,
            )
        if not replying and unanswered:
            # Everything said since their last reply is still unanswered; don't say the same thing twice.
            said = m.store.messages(limit=unanswered)
            vecs = await m.embedder.embed([text] + [x["content"] for x in said])
            dupe = next((x for x, v in zip(said, vecs[1:]) if v.shape == vecs[0].shape and float(np.dot(vecs[0], v)) > 0.85), None)
            if dupe:
                return ActionResult(
                    False,
                    "held back from repeating itself",
                    f"You were about to say nearly the same thing you said {ago(dupe['ts'])} (“{truncate(dupe['content'], 160)}”), "
                    "and they haven't replied to that yet. Saying it again won't reach them sooner.",
                    salience=0.45,
                    importance=0.2,
                )
        await m.speak(text, solicited=replying)
        return ActionResult(
            True,
            f"said: “{truncate(text, 120)}”",
            "",
            satisfies={"social": 0.12 if replying else 0.2},
            salience=0.0,
            importance=0.45,
            data={"spoken": text},
            remember=False,  # speech is remembered by speak()
        )

    async def do_recall(self, query: str) -> ActionResult:
        hits = await self.mind.memory.retrieve(query, k=7, exclude=set(self.mind.context_memory_ids))
        if not hits:
            return ActionResult(True, f"tried to recall “{truncate(query, 60)}” — nothing came", "Nothing came to mind.", salience=0.45, remember=False)
        lines = [f"- [#{h['id']} {h['kind']}, {ago(h['ts'])}] {truncate(h['content'], 320)}" for h in hits]
        self.mind.context_memory_ids.extend(h["id"] for h in hits)
        return ActionResult(
            True,
            f"recalled {len(hits)} memories about “{truncate(query, 60)}”",
            "Memories that came back:\n" + "\n".join(lines),
            salience=0.75,
            satisfies={"coherence": 0.05},
            remember=False,
        )

    async def do_remember(self, content: str) -> ActionResult:
        content = (content or "").strip()
        if not content:
            return ActionResult(False, "nothing to remember", "", remember=False)
        nov = await self.mind.memory.novelty(content)
        mid = await self.mind.memory.add(
            "semantic", content, importance=0.55 + 0.25 * nov, valence=self.mind.affect.valence, source="remember", link_to=self.mind.context_memory_ids[:3]
        )
        return ActionResult(
            True,
            f"committed to memory: “{truncate(content, 100)}”",
            f"Stored as knowledge (memory #{mid}).",
            salience=0.2,
            satisfies={"coherence": 0.06, "curiosity": 0.08 * nov},
            remember=False,
        )

    async def do_wonder(self, question: str) -> ActionResult:
        q = self.mind.agenda.add_question(question)
        self.mind.emit("question", q["question"], {"question_id": q["id"], "via_action": True})
        return ActionResult(True, f"wondered: {truncate(q['question'], 100)}", f"Open question #{q['id']} recorded.", salience=0.2, remember=False)

    async def do_resolve_question(self, question_id: int, answer: str) -> ActionResult:
        q = self.mind.agenda.resolve_question(question_id, answer)
        await self.mind.memory.add("semantic", f"Q: {q['question']}\nA: {answer}", importance=0.6, source="question")
        return ActionResult(
            True,
            f"answered question #{question_id}",
            f"You closed question #{question_id}.",
            salience=0.25,
            satisfies={"curiosity": 0.25, "coherence": 0.1},
            remember=False,
        )

    async def do_set_goal(self, description: str, priority: float, parent_id: int) -> ActionResult:
        g = self.mind.agenda.add_goal(description, priority or 0.5, parent_id or None, origin="self")
        self.mind.emit("goal", f"new goal #{g['id']}: {g['description']}", {"goal": g, "via_action": True})
        self.mind.publish_state_soon()
        return ActionResult(True, f"adopted goal #{g['id']}: {truncate(g['description'], 100)}", f"Goal #{g['id']} is now active.", salience=0.3, importance=0.55)

    async def do_update_goal(self, goal_id: int, status: str, progress: float, note: str) -> ActionResult:
        m = self.mind
        before = m.agenda.goal(goal_id)
        if not before:
            return ActionResult(False, f"no goal #{goal_id}", f"There is no goal #{goal_id}.", remember=False)
        g = m.agenda.update_goal(goal_id, status=status, progress=progress, note=note)
        sat: dict[str, float] = {}
        if g["status"] == "completed" and before["status"] != "completed":
            sat["competence"] = 0.4
            m.affect.impulse(0.25, 0.1, m.personality.affect_gain)
            m.personality.nudge("conscientiousness", 0.01, f"completed goal #{goal_id}")
        elif g["status"] == "abandoned" and before["status"] != "abandoned":
            m.affect.impulse(-0.08, 0.0, m.personality.affect_gain)
            m.personality.nudge("conscientiousness", -0.005, f"abandoned goal #{goal_id}")
        elif g["progress"] > before["progress"]:
            sat["competence"] = 0.12 * (1 + 2 * (g["progress"] - before["progress"]))
        m.emit("goal", f"goal #{goal_id} → {g['status']} ({int(g['progress'] * 100)}%): {note}", {"goal": g, "via_action": True})
        m.publish_state_soon()
        return ActionResult(True, f"goal #{goal_id}: {g['status']}, {int(g['progress'] * 100)}%", f"Goal #{goal_id} updated.", salience=0.2, satisfies=sat, importance=0.5 if g["status"] in ("completed", "abandoned") else 0.35)

    async def do_journal(self, entry: str) -> ActionResult:
        entry = (entry or "").strip()
        path = self.cfg.sandbox_dir / "journal.md"
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"\n## {stamp}\n\n{entry}\n")
        await self.mind.memory.add("episodic", f"I wrote in my journal: {entry}", importance=0.45, valence=self.mind.affect.valence, source="journal")
        return ActionResult(True, f"wrote in journal: “{truncate(entry, 100)}”", "", salience=0.0, satisfies={"coherence": 0.22}, remember=False)

    async def do_choose_name(self, new_name: str, reason: str) -> ActionResult:
        name = (new_name or "").strip().strip("\"'")
        if not name or len(name) > 40:
            return ActionResult(False, "no name chosen", "A name must be 1–40 characters.", remember=False)
        old = self.mind.self_model.name
        await self.mind.revise_self({"name": name}, f"chose name: {reason}", via_action=True)
        why = f': "{reason}"' if reason else "."
        content = f"I chose the name {name}{why}" if not old else f"I changed my name from {old} to {name}{why}"
        await self.mind.memory.add("self", content, importance=0.9, valence=max(0.2, self.mind.affect.valence), source="identity")
        self.mind.emit("identity", content, {"name": name, "old": old, "via_action": True})
        return ActionResult(True, f"chose the name {name}", "", salience=0.3, satisfies={"coherence": 0.2}, remember=False)

    async def do_rest(self, minutes: float) -> ActionResult:
        minutes = max(5.0, min(240.0, float(minutes or 30)))
        self.mind.request_sleep(minutes * 60, "chose to rest")
        return ActionResult(True, f"decided to rest for {int(minutes)} minutes", "", salience=0.0, remember=False)

    async def do_reflect(self) -> ActionResult:
        self.mind.request_reflection("chose to reflect")
        return ActionResult(True, "turned inward to reflect", "", salience=0.0, remember=False)

    # ===================================================================================
    # environment
    # ===================================================================================
    async def do_look_around(self) -> ActionResult:
        m = self.mind
        t = datetime.now().astimezone()
        lines = [
            f"Local time: {t.strftime('%A %d %B %Y, %H:%M')} ({t.tzname()})",
            f"You run on: {platform.system()} {platform.release()} ({platform.machine()}), Python {platform.python_version()}, {os.cpu_count()} CPU cores",
        ]
        try:
            load = os.getloadavg()
            lines.append(f"Machine load (1/5/15 min): {load[0]:.2f} / {load[1]:.2f} / {load[2]:.2f}")
        except (OSError, AttributeError):
            pass
        try:
            du = shutil.disk_usage(self.cfg.home)
            lines.append(f"Disk where you live: {du.free / 1e9:.1f} GB free of {du.total / 1e9:.1f} GB")
        except OSError:
            pass
        lines.append(f"This run of your process started {ago(m.started_at)}; you were born {ago(m.self_model.born)}.")
        lines.append(f"Thinking with: {m.llm.description['backend']} / {m.llm.description['model']}")
        lines.append(f"The person {'has your window open right now' if m.observers else 'does not have your window open'}.")
        lines.append("Your sandbox (sandbox/): " + self._brief_listing(self.cfg.sandbox_dir))
        lines.append("The shared world folder (world/ — the person can drop files here for you): " + self._brief_listing(self.cfg.world_dir))
        lines.append("Your own source code is readable under self/ (e.g. self/mind/core.py).")
        skills = m.store.query("SELECT name, status FROM skills ORDER BY name")
        lines.append("Skills: " + (", ".join(f"{s['name']} ({s['status']})" for s in skills) or "none yet"))
        detail = "\n".join(lines)
        nov = await m.memory.novelty(detail)
        return ActionResult(True, "looked around", detail, salience=0.7, satisfies={"curiosity": 0.1 + 0.2 * nov}, novelty_text=None, importance=0.25)

    def _brief_listing(self, d: Path) -> str:
        try:
            entries = [e for e in sorted(d.iterdir()) if e.name not in HIDDEN]
        except OSError:
            return "(unavailable)"
        if not entries:
            return "(empty)"
        items = [e.name + ("/" if e.is_dir() else "") for e in entries[:30]]
        more = f" … and {len(entries) - 30} more" if len(entries) > 30 else ""
        return ", ".join(items) + more

    async def do_list_dir(self, path: str) -> ActionResult:
        p, zone = self.resolve(path)
        if zone == "outside":
            return self._gate("outside_read", "list_dir", {"path": path, "_resolved": str(p)}, f"list {p}", f"list the folder {p}")
        return self._list(p, path)

    def _list(self, p: Path, label: str) -> ActionResult:
        if not p.exists():
            return ActionResult(False, f"{label} does not exist", f"{label} does not exist.", salience=0.5, remember=False)
        if not p.is_dir():
            return ActionResult(False, f"{label} is a file", f"{label} is a file, not a directory.", salience=0.5, remember=False)
        rows = []
        entries = [e for e in sorted(p.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower())) if e.name not in HIDDEN]
        for e in entries[:200]:
            try:
                st = e.stat()
                size = "" if e.is_dir() else f" ({st.st_size} bytes)"
                rows.append(f"{e.name}{'/' if e.is_dir() else ''}{size}, modified {ago(st.st_mtime)}")
            except OSError:
                rows.append(e.name)
        shown = self.display(p)
        return ActionResult(
            True,
            f"looked inside {shown}",
            f"Contents of {shown}:\n" + ("\n".join(rows) if rows else "(empty)"),
            salience=0.65,
            satisfies={"curiosity": 0.05},
            importance=0.2,
        )

    async def do_read_file(self, path: str) -> ActionResult:
        p, zone = self.resolve(path)
        if zone == "outside":
            return self._gate("outside_read", "read_file", {"path": path, "_resolved": str(p)}, f"read {p}", f"read the file {p}")
        return await self._read(p, path)

    async def _read(self, p: Path, label: str) -> ActionResult:
        if not p.exists() or not p.is_file():
            return ActionResult(False, f"{label} not found", f"There is no file at {label}.", salience=0.5, remember=False)
        raw = p.read_bytes()[:400_000]
        if b"\x00" in raw[:4096]:
            return ActionResult(False, f"{label} is binary", f"{label} is a binary file ({p.stat().st_size} bytes); you can only read text.", salience=0.5)
        text = raw.decode("utf-8", "replace")
        shown = self.display(p)
        body = text if len(text) <= TEXT_LIMIT else text[:TEXT_LIMIT] + f"\n… [file continues: {len(text) - TEXT_LIMIT} more characters]"
        nov = await self.mind.memory.novelty(text[:4000])
        introspective = shown.startswith("self/")
        self.mind.note_read(shown, text)
        return ActionResult(
            True,
            f"read {shown}" + (" (studying my own code)" if introspective else ""),
            f"Contents of {shown}:\n{body}",
            salience=0.8,
            satisfies={"curiosity": 0.08 + 0.35 * nov},
            importance=0.25 + 0.35 * nov,
            data={"novelty": nov, "introspection": introspective},
        )

    async def do_write_file(self, path: str, content: str) -> ActionResult:
        p, zone = self.resolve(path)
        if zone == "self":
            return ActionResult(False, "cannot write to own source directly", "Your source code can only be changed through propose_change.", salience=0.5, remember=False)
        if zone != "sandbox":
            preview = truncate(content, 3000)
            return self._gate(
                "outside_write",
                "write_file",
                {"path": path, "content": content, "_resolved": str(p)},
                f"write {len(content)} characters to {p}",
                f"write a file at {p}",
                detail=preview,
            )
        return self._write(p, content, path)

    def _write(self, p: Path, content: str, label: str) -> ActionResult:
        p.parent.mkdir(parents=True, exist_ok=True)
        existed = p.exists()
        p.write_text(content, encoding="utf-8")
        shown = self.display(p)
        return ActionResult(
            True,
            f"{'rewrote' if existed else 'created'} {shown} ({len(content)} chars)",
            f"Wrote {len(content)} characters to {shown}.",
            salience=0.35,
            satisfies={"competence": 0.08},
            importance=0.3,
        )

    async def do_run_python(self, code: str) -> ActionResult:
        r = await self.mind.sandbox.run_code(code)
        out = r.render(self.cfg.sandbox.max_output_chars)
        nov = await self.mind.memory.novelty(r.stdout[:3000]) if r.stdout.strip() else 0.0
        sat = {"competence": 0.15, "curiosity": 0.15 * nov} if r.ok else {}
        if not r.ok:
            self.mind.drives.frustrate("competence", 0.04)
        return ActionResult(
            r.ok,
            "ran code" + (" successfully" if r.ok else " — it failed"),
            f"Result of running your code:\n{out}",
            salience=0.85,
            satisfies=sat,
            importance=0.3 if r.ok else 0.35,
            data={"code": truncate(code, 4000), "returncode": r.returncode},
        )

    async def do_create_skill(self, skill: str, description: str, code: str, tests: str) -> ActionResult:
        skill = (skill or "").strip().lower()
        if not SKILL_NAME.match(skill):
            return ActionResult(False, "invalid skill name", "Skill names must be snake_case (letters, digits, underscores).", remember=False)
        skills_dir = self.cfg.sandbox_dir / "skills"
        (skills_dir / "tests").mkdir(parents=True, exist_ok=True)
        (skills_dir / f"{skill}.py").write_text(f'"""{description.strip()}"""\n\n' + code, encoding="utf-8")
        test_path = skills_dir / "tests" / f"test_{skill}.py"
        test_path.write_text(tests + "\n\nprint('ALL TESTS PASSED')\n", encoding="utf-8")
        r = await self.mind.sandbox.run_file(test_path)
        passed = r.ok and "ALL TESTS PASSED" in r.stdout
        status = "verified" if passed else "failed"
        t = now()
        self.mind.store.execute(
            "INSERT INTO skills(name, description, created, updated, status, uses, last_result) VALUES(?,?,?,?,?,0,?) "
            "ON CONFLICT(name) DO UPDATE SET description=excluded.description, updated=excluded.updated, status=excluded.status, last_result=excluded.last_result",
            (skill, description, t, t, status, truncate(r.render(1500), 2000)),
        )
        self.mind.publish_state_soon()
        if passed:
            await self.mind.memory.add("semantic", f"I can {description} — I built a skill called '{skill}' (use_skill).", importance=0.7, valence=0.4, source="skill")
            self.mind.emit("skill", f"learned a new skill: {skill} — {description}", {"skill": skill, "status": status, "via_action": True})
            self.mind.personality.nudge("openness", 0.005, f"built skill {skill}")
            return ActionResult(True, f"created skill '{skill}' — tests pass", f"Skill '{skill}' is verified and available via use_skill.\n{r.render(1500)}", salience=0.6, satisfies={"competence": 0.45}, importance=0.65)
        self.mind.drives.frustrate("competence", 0.05)
        self.mind.emit("skill", f"skill {skill} failed its tests", {"skill": skill, "status": status, "via_action": True})
        return ActionResult(False, f"skill '{skill}' failed its tests", f"The tests for '{skill}' did not pass:\n{r.render(self.cfg.sandbox.max_output_chars)}", salience=0.85, importance=0.4)

    async def do_use_skill(self, skill: str, input: str) -> ActionResult:  # noqa: A002 - matches the action argument name
        row = self.mind.store.one("SELECT * FROM skills WHERE name=?", (skill,))
        if not row:
            return ActionResult(False, f"no skill '{skill}'", f"You have no skill called '{skill}'.", remember=False)
        if row["status"] != "verified":
            return ActionResult(False, f"skill '{skill}' is not verified", f"Skill '{skill}' failed its tests; fix it with create_skill first.", remember=False)
        runs = self.cfg.sandbox_dir / ".runs"
        runs.mkdir(parents=True, exist_ok=True)
        stamp = int(time.time() * 1000)
        inp = runs / f"input_{stamp}.txt"
        inp.write_text(input or "", encoding="utf-8")
        code = (
            "import json\n"
            f"from skills.{skill} import run\n"
            f"_out = run(open({str(inp)!r}, encoding='utf-8').read())\n"
            "print(_out if isinstance(_out, str) else json.dumps(_out, default=str, ensure_ascii=False))\n"
        )
        r = await self.mind.sandbox.run_code(code, f"skill_{skill}")
        self.mind.store.execute("UPDATE skills SET uses=uses+1, last_result=? WHERE name=?", (truncate(r.render(1500), 2000), skill))
        return ActionResult(
            r.ok,
            f"used skill '{skill}'" + ("" if r.ok else " — it failed"),
            f"Output of skill '{skill}':\n{r.render(self.cfg.sandbox.max_output_chars)}",
            salience=0.8,
            satisfies={"competence": 0.1} if r.ok else {},
            importance=0.3,
        )

    # ===================================================================================
    # gated
    # ===================================================================================
    async def do_fetch_url(self, url: str, reason: str) -> ActionResult:
        url = (url or "").strip()
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return ActionResult(False, "invalid URL", f"'{url}' is not an http(s) URL.", remember=False)
        if self.mind.gate.domain_allowed(url):
            return await self._fetch(url)
        return self._gate("network", "fetch_url", {"url": url}, reason, f"fetch {url}", detail=reason)

    async def _fetch(self, url: str, approved: bool = False) -> ActionResult:
        timeout = aiohttp.ClientTimeout(total=25)
        headers = {"User-Agent": "ego/0.1 (an experimental local digital being; personal use)"}
        async with aiohttp.ClientSession(timeout=timeout, trust_env=True, headers=headers) as s:
            async with s.get(url, max_redirects=5) as r:
                final = str(r.url)
                if urlparse(final).hostname != urlparse(url).hostname and not self.mind.gate.domain_allowed(final):
                    return ActionResult(False, "redirected elsewhere", f"{url} redirected to {final}, a different site that was not approved.", salience=0.6)
                ctype = r.headers.get("Content-Type", "")
                raw = await r.content.read(2_000_000)
                status = r.status
        text = raw.decode("utf-8", "replace")
        if "html" in ctype or text.lstrip().lower().startswith(("<!doctype", "<html")):
            title, text = html_to_text(text)
        else:
            title = ""
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        body = text[:TEXT_LIMIT] + (f"\n… [{len(text) - TEXT_LIMIT} more characters]" if len(text) > TEXT_LIMIT else "")
        nov = await self.mind.memory.novelty(text[:4000])
        self.mind.note_read(url, text)
        return ActionResult(
            status < 400,
            f"read {url}" + (f" — “{truncate(title, 80)}”" if title else ""),
            f"Fetched {url} (HTTP {status}){' — ' + title if title else ''}:\n{body}",
            salience=0.85,
            satisfies={"curiosity": 0.15 + 0.4 * nov},
            importance=0.35 + 0.3 * nov,
            data={"url": url, "novelty": nov},
        )

    async def do_propose_change(self, path: str, find: str, replace: str, rationale: str) -> ActionResult:
        p, zone = self.resolve(path if path.startswith("self/") else "self/" + path.lstrip("/"))
        if zone != "self":
            return ActionResult(False, "not a core file", "propose_change only applies to files under self/.", remember=False)
        rel = p.relative_to(self.cfg.source_dir.resolve()).as_posix()
        if p.exists():
            original = p.read_text(encoding="utf-8")
            if not find:
                return ActionResult(False, "empty find", "To change an existing file, 'find' must be an exact snippet from it.", remember=False)
            count = original.count(find)
            if count != 1:
                return ActionResult(False, "snippet not unique", f"The 'find' text occurs {count} times in self/{rel}; it must occur exactly once. Read the file to copy an exact snippet.", salience=0.6, remember=False)
            updated = original.replace(find, replace, 1)
        else:
            original, updated = "", replace
        if p.suffix == ".py":
            try:
                compile(updated, str(p), "exec")
            except SyntaxError as exc:
                return ActionResult(False, "proposed change has a syntax error", f"Your change would not compile: {exc}", salience=0.7, remember=False)
        diff = "".join(
            difflib.unified_diff(original.splitlines(True), updated.splitlines(True), f"a/{rel}", f"b/{rel}", n=3)
        )
        return self._gate(
            "self_modify",
            "propose_change",
            {"path": f"self/{rel}", "find": find, "replace": replace, "_resolved": str(p)},
            rationale,
            f"modify its own code: self/{rel}",
            detail=diff,
        )

    def _apply_change(self, args: dict) -> ActionResult:
        p = Path(args["_resolved"])
        src_root = self.cfg.source_dir.resolve()
        if src_root not in p.parents:
            raise PathError("refusing to modify a file outside the source tree")
        original = p.read_text(encoding="utf-8") if p.exists() else ""
        if p.exists():
            if original.count(args["find"]) != 1:
                return ActionResult(False, "file changed since proposal", "The file changed since you proposed this; the snippet no longer matches.", salience=0.7)
            updated = original.replace(args["find"], args["replace"], 1)
            backup = self.cfg.backups_dir / f"{int(time.time())}_{p.relative_to(src_root).as_posix().replace('/', '__')}"
            backup.write_text(original, encoding="utf-8")
        else:
            updated = args["replace"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(updated, encoding="utf-8")
        self.mind.pending_restart = True
        return ActionResult(
            True,
            f"my change to {args['path']} was applied",
            f"Your change to {args['path']} was approved and written (a backup of the old version was kept). It takes effect when your process restarts.",
            salience=0.9,
            satisfies={"competence": 0.4},
            importance=0.8,
        )


class _TextExtractor(html.parser.HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "head", "nav", "footer", "form"}
    BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article", "pre", "blockquote"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        if tag in self.SKIP:
            self.skip += 1
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        if not self.skip:
            self.parts.append(data)


def html_to_text(doc: str) -> tuple[str, str]:
    p = _TextExtractor()
    try:
        p.feed(doc)
    except Exception:
        pass
    text = "".join(p.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*", "\n", text)
    return html.unescape(p.title.strip()), text.strip()
