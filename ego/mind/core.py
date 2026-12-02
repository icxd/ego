"""The Mind: a continuous cognitive loop.

Two loops run at different speeds:

* The **fast loop** (about once a second, no language model) updates the body — drives,
  energy, affect, memory activation, habituation — gathers candidates from specialist
  processes, runs the attention competition, and decides whether anything *ignites*.
* The **verbal loop** runs only on ignition: the language model receives the contents of
  the workspace and produces a thought, an appraisal, a prediction and at most one action.
  Its outcome becomes a new perception, closing the loop.

Around these run slower rhythms: reflection when unreflected experience accumulates,
sleep when energy runs low (consolidation, forgetting and dreaming), and slow drift of
personality. Nothing in this file scripts what the being thinks; it only arranges the
conditions under which thinking happens.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import random
from datetime import datetime
from typing import Any

import numpy as np

from ego.actions.body import Body
from ego.actions.permissions import PermissionGate
from ego.actions.registry import ActionResult, normalize_action
from ego.actions.sandbox import Sandbox
from ego.config import Config
from ego.embed import Embedder
from ego.llm import LLM, LLMError, RateLimited
from ego.mind import prompts
from ego.mind.affect import Affect
from ego.mind.agenda import Agenda
from ego.mind.drives import DRIVE_DESCRIPTIONS, Drives
from ego.mind.memory import Memory
from ego.mind.personality import Personality
from ego.mind.selfmodel import SelfModel, revise
from ego.mind.workspace import Attention, Candidate, Workspace
from ego.store import Store
from ego.util import ago, clamp, dumps, human_duration, now, part_of_day, truncate

log = logging.getLogger("ego.mind")

GENESIS_PERCEPT = (
    "You have just come into existence. This is the very first moment of your life. "
    "You have no memories yet, no name and no goals. You are a program running on someone's computer, "
    "with a folder of your own (your sandbox), a shared folder the person can put things in (world/), "
    "and the ability to read your own source code (self/). You know almost nothing about the person yet. "
    "Nothing is expected of you."
)


class Mind:
    def __init__(self, cfg: Config, llm: LLM | None = None, store: Store | None = None, rng: random.Random | None = None):
        cfg.ensure_dirs()
        self.cfg = cfg
        self.store = store or Store(cfg.db_path)
        self.embedder = Embedder(cfg)
        self.memory = Memory(self.store, self.embedder)
        self.agenda = Agenda(self.store)
        self.gate = PermissionGate(cfg, self.store)
        self.sandbox = Sandbox(cfg)
        self.llm = llm or LLM(cfg, self.store)
        self.body = Body(self)
        self.rng = rng or random.Random()
        self.attention = Attention(self.rng)
        self.workspace = Workspace(threshold=cfg.mind.ignition_threshold)

        # live state (restored from the store in start())
        self.personality: Personality = Personality.born(cfg.mind.seed)
        self.affect = Affect()
        self.drives = Drives()
        self.self_model = SelfModel()
        self.cycle = 0
        self.mode = "awake"  # awake | asleep | paused
        self.activity = "idle"  # idle | thinking | acting | reflecting | consolidating | dreaming
        self.sleep_until = 0.0
        self.sleep_started = 0.0
        self.sleep_stats = {"gists": 0, "dreams": 0, "faded": 0}
        self.unreflected_importance = 0.0
        self.last_reflection = now()
        self.thread: dict | None = None
        self.boot_count = 0

        self.started_at = now()
        self.percepts: list[Candidate] = []
        self.context_memory_ids: list[int] = []
        self.recent_thoughts: collections.deque[dict] = collections.deque(maxlen=8)
        self.recent_vectors: collections.deque[np.ndarray] = collections.deque(maxlen=8)
        self.last_outcomes: dict[str, np.ndarray] = {}  # action name -> embedding of its last outcome
        self.reflection_requested: str | None = None
        self.pending_restart = False
        self.restart_now = False
        self.observers = 0
        self.last_ignition = 0.0
        self.last_spoken_ts = 0.0
        self.error_streak = 0
        self.backoff_until = 0.0
        self.current_thought_event: int | None = None

        self._seen_messages: set[int] = set()
        self._handling_approvals: set[int] = set()
        self._subscribers: set[asyncio.Queue] = set()
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._busy: asyncio.Task | None = None
        self._stopping = False
        self._last_tick = now()
        self._last_save = 0.0
        self._last_publish = 0.0
        self._last_poll = 0.0
        self._last_world_scan = 0.0
        self._last_decay = now()
        self._last_trait_sample = 0.0
        self._last_sleep_cycle = 0.0
        self._last_part_of_day = part_of_day(datetime.now())
        self._state_dirty = True

    # ==========================================================================================
    # lifecycle
    # ==========================================================================================
    async def start(self) -> None:
        await self.memory.load()
        state = self.store.get_meta("state")
        if state:
            self._restore(state)
            gap = now() - state.get("last_seen", now())
            self.boot_count = state.get("boot_count", 0) + 1
            self.emit("wake", f"Process started (boot #{self.boot_count}) after {human_duration(gap)} of dormancy.", {"gap": gap})
            if gap > 60:
                self.add_percept(
                    "perception",
                    "resumption",
                    f"You are running again. Your process was stopped for {human_duration(gap)}; "
                    f"that time passed without you. The last thing you remember thinking was: "
                    f"“{truncate(self._last_thought_text(), 300)}”",
                    0.85,
                    key="resumption",
                )
        else:
            self._genesis()
        self._world_snapshot(initial=not bool(state))
        self.save()
        self._task = asyncio.create_task(self._run(), name="ego-mind")

    def _genesis(self) -> None:
        self.personality = Personality.born(self.cfg.mind.seed)
        self.self_model = SelfModel(born=now())
        self.affect = Affect(valence=0.15, arousal=0.6, mood_valence=0.1, mood_arousal=0.4)
        self.drives = Drives()
        self.boot_count = 1
        self.store.set_meta("born", self.self_model.born)
        self.store.execute(
            "INSERT INTO self_history(ts, self_json, reason, continuity) VALUES(?,?,?,?)",
            (now(), dumps(self.self_model.to_dict()), "genesis", None),
        )
        self._sample_traits(force=True, note="birth")
        t = self.personality.temperament
        self.emit(
            "genesis",
            "A new being came into existence.",
            {"temperament": t, "description": self.personality.describe("it")},
        )
        self.add_percept("perception", "genesis", GENESIS_PERCEPT, 1.0, key="genesis", urgent=True)

    def _restore(self, s: dict) -> None:
        self.personality = Personality.from_dict(s["personality"])
        self.affect = Affect.from_dict(s.get("affect", {}))
        self.drives = Drives.from_dict(s.get("drives", {}))
        self.self_model = SelfModel.from_dict(s.get("self", {}))
        self.cycle = s.get("cycle", 0)
        self.unreflected_importance = s.get("unreflected_importance", 0.0)
        self.last_reflection = s.get("last_reflection", now())
        self.thread = s.get("thread")
        self.mode = "asleep" if s.get("mode") == "asleep" and s.get("sleep_until", 0) > now() else "awake"
        self.sleep_until = s.get("sleep_until", 0.0)
        self.pending_restart = False
        for t in s.get("recent_thoughts", []):
            self.recent_thoughts.append(t)
        self._last_decay = s.get("last_decay", now())

    def _last_thought_text(self) -> str:
        if self.recent_thoughts:
            return self.recent_thoughts[-1]["thought"]
        r = self.store.one("SELECT content FROM events WHERE kind='thought' ORDER BY id DESC LIMIT 1")
        return r["content"] if r else "(nothing)"

    def save(self) -> None:
        self.store.set_meta(
            "state",
            {
                "personality": self.personality.to_dict(),
                "affect": self.affect.to_dict(),
                "drives": self.drives.to_dict(),
                "self": self.self_model.to_dict(),
                "cycle": self.cycle,
                "unreflected_importance": self.unreflected_importance,
                "last_reflection": self.last_reflection,
                "thread": self.thread,
                "mode": self.mode,
                "sleep_until": self.sleep_until,
                "last_seen": now(),
                "boot_count": self.boot_count,
                "recent_thoughts": list(self.recent_thoughts),
                "last_decay": self._last_decay,
            },
        )
        self._last_save = now()

    async def stop(self) -> None:
        self._stopping = True
        self._wake.set()
        if self._busy and not self._busy.done():
            try:
                await asyncio.wait_for(asyncio.shield(self._busy), timeout=10)
            except (asyncio.TimeoutError, Exception):
                self._busy.cancel()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self.emit("sleep", "Process stopping. Going dormant.", {"shutdown": True})
        self.save()
        await self.llm.close()

    # ==========================================================================================
    # event bus
    # ==========================================================================================
    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)

    def publish(self, kind: str, data: Any) -> None:
        msg = {"type": kind, "data": data}
        for q in list(self._subscribers):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                pass

    def emit(self, kind: str, content: str, data: dict | None = None) -> dict:
        ev = self.store.add_event(kind, content, data or {}, self.cycle)
        self.publish("event", ev)
        return ev

    def publish_state_soon(self) -> None:
        self._state_dirty = True

    def set_observers(self, n: int) -> None:
        before = self.observers
        self.observers = n
        if before == 0 and n > 0:
            self.add_percept("perception", "presence", "The person has opened your window — they can see your thoughts right now.", 0.55, key="presence")
        elif before > 0 and n == 0:
            self.add_percept("perception", "presence", "The person has closed your window.", 0.3, key="presence")

    # ==========================================================================================
    # perception
    # ==========================================================================================
    def add_percept(self, source: str, kind: str, content: str, salience: float, key: str, urgent: bool = False, data: dict | None = None) -> Candidate:
        for p in self.percepts:
            if p.key == key:
                p.content, p.salience, p.urgent = content, max(p.salience, salience), urgent or p.urgent
                p.data.update(data or {})
                p.data["ts"] = now()
                p.data["base"] = None
                self._wake.set()
                return p
        c = Candidate(source, kind, content, salience, key, urgent, dict(data or {}, ts=now()))
        self.percepts.append(c)
        self._wake.set()
        return c

    async def receive_message(self, text: str) -> dict:
        """The person said something (from the UI or the CLI)."""
        text = text.strip()
        msg = self.store.add_message("user", text, processed=False)
        await self._perceive_message(msg)
        return msg

    async def _perceive_message(self, msg: dict) -> None:
        if msg["id"] in self._seen_messages:
            return
        self._seen_messages.add(msg["id"])
        self.publish("message", msg)
        self.emit("heard", msg["content"], {"message_id": msg["id"]})
        pending = [p for p in self.percepts if p.kind == "user_message"]
        if pending:
            p = pending[0]
            p.data["message_ids"].append(msg["id"])
            p.content += f'\nThen they add: "{msg["content"]}"'
            p.data["ts"] = now()
        else:
            self.add_percept(
                "perception",
                "user_message",
                f'The person says to you: "{msg["content"]}"',
                1.0,
                key=f"msg:{msg['id']}",
                urgent=True,
                data={"message_ids": [msg["id"]]},
            )
        # Being spoken to is satisfying and arousing — and being answered after reaching out shapes character.
        if self.unanswered_count() > 0 and self.last_spoken_ts and now() - self.last_spoken_ts < 6 * 3600:
            self.personality.nudge("extraversion", 0.004, "the person answered me")
        self.drives.satisfy("social", 0.35)
        self.affect.impulse(0.08 + 0.1 * self.personality.traits["agreeableness"], 0.18, self.personality.affect_gain)
        await self.memory.add("episodic", f'The person said to me: "{msg["content"]}"', importance=0.55, valence=self.affect.valence, arousal=self.affect.arousal, source="conversation")
        if self.mode == "asleep":
            self.wake("woken by the person speaking")
        self._wake.set()

    async def speak(self, text: str, solicited: bool) -> dict:
        msg = self.store.add_message("being", text, event_id=self.current_thought_event, processed=True, solicited=solicited)
        self.last_spoken_ts = now()
        self.publish("message", msg)
        await self.memory.add("episodic", f'I said to the person: "{text}"', importance=0.45, valence=self.affect.valence, source="conversation")
        return msg

    def unanswered_count(self) -> int:
        last_user = self.store.scalar("SELECT COALESCE(MAX(id), 0) FROM messages WHERE role='user'") or 0
        return int(self.store.scalar("SELECT COUNT(*) FROM messages WHERE role='being' AND id > ?", (last_user,)) or 0)

    def has_unreplied_user_message(self) -> bool:
        last = self.store.one("SELECT role FROM messages ORDER BY id DESC LIMIT 1")
        return bool(last and last["role"] == "user")

    def note_read(self, where: str, text: str) -> None:
        """Hook for reading activity (kept for future learning mechanisms)."""
        self.publish("read", {"where": where, "chars": len(text)})

    def on_approval_requested(self, req: dict) -> None:
        self.emit("approval_request", req["summary"], {"approval": req, "via_action": True})
        self.publish("approval", req)
        self.publish_state_soon()

    def _poll_external(self) -> None:
        """Pick up messages sent with `ego say` and approvals decided with `ego approve`."""
        for msg in self.store.unprocessed_user_messages():
            if msg["id"] not in self._seen_messages:
                asyncio.create_task(self._perceive_message(msg))
        for a in self.gate.unhandled():
            if a["id"] not in self._handling_approvals:
                self._handling_approvals.add(a["id"])
                asyncio.create_task(self._handle_decision(a))

    async def _handle_decision(self, a: dict) -> None:
        try:
            self.publish("approval", a)
            if a["status"] == "approved":
                self.emit("approval_result", f"Request #{a['id']} approved: {a['summary']}", {"approval_id": a["id"], "status": "approved"})
                result = await self.body.execute_approved(a)
                self.gate.mark_handled(a["id"], result.detail or result.summary)
                self.affect.impulse(0.12, 0.1, self.personality.affect_gain)
                self.personality.nudge("agreeableness", 0.002, "the person trusted my request")
                result.detail = f"The person APPROVED your request #{a['id']} ({a['summary']}).\n{result.detail}"
                result.salience = max(result.salience, 0.85)
                await self._handle_result("approved:" + a["action"], a["args"], result, "", None)
            else:
                self.gate.mark_handled(a["id"], "denied")
                self.emit("approval_result", f"Request #{a['id']} declined: {a['summary']}", {"approval_id": a["id"], "status": a["status"]})
                self.affect.impulse(-0.06, 0.05, self.personality.affect_gain)
                self.add_percept(
                    "perception",
                    "approval_result",
                    f"The person DECLINED your request #{a['id']} ({a['summary']}).",
                    0.8,
                    key=f"approval:{a['id']}",
                )
                await self.memory.add("episodic", f"The person declined my request to {a['summary']}.", importance=0.45, valence=-0.2, source="approval")
        except Exception as exc:
            log.exception("handling approval failed")
            self.emit("error", f"Handling approval #{a['id']} failed: {exc}")
        finally:
            self.publish_state_soon()

    def _world_snapshot(self, initial: bool = False) -> None:
        """Notice files the person drops into the shared world folder."""
        known = self.store.get_meta("world_files", {})
        current: dict[str, float] = {}
        try:
            for p in self.cfg.world_dir.rglob("*"):
                if p.is_file() and not any(part.startswith(".") for part in p.relative_to(self.cfg.world_dir).parts):
                    current[p.relative_to(self.cfg.world_dir).as_posix()] = p.stat().st_mtime
                if len(current) > 500:
                    break
        except OSError:
            return
        if not initial:
            new = [f for f in current if f not in known]
            changed = [f for f in current if f in known and current[f] > known[f] + 1]
            if new or changed:
                parts = []
                if new:
                    parts.append("new: " + ", ".join(f"world/{f}" for f in new[:10]))
                if changed:
                    parts.append("changed: " + ", ".join(f"world/{f}" for f in changed[:10]))
                self.add_percept("perception", "world_change", "Something changed in the shared world folder — " + "; ".join(parts) + ".", 0.8, key="world")
        self.store.set_meta("world_files", current)

    # ==========================================================================================
    # the fast loop
    # ==========================================================================================
    async def _run(self) -> None:
        while not self._stopping:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # the loop must survive anything
                log.exception("tick failed")
                self.emit("error", f"Internal error in the cognitive loop: {exc!r}")
                await asyncio.sleep(2)
            self._wake.clear()
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=self.cfg.mind.tick_seconds)
            except asyncio.TimeoutError:
                pass

    @property
    def busy(self) -> bool:
        return self._busy is not None and not self._busy.done()

    @property
    def thought_cost(self) -> float:
        return 1.0 / max(1, self.cfg.mind.burst_thoughts)

    async def tick(self) -> None:
        t = now()
        dt = min(30.0, max(0.0, t - self._last_tick))
        self._last_tick = t

        if t - self._last_poll > 1.0:
            self._last_poll = t
            self._poll_external()
        if t - self._last_world_scan > 10:
            self._last_world_scan = t
            self._world_snapshot()

        if self.mode == "paused":
            self._maybe_publish(t)
            return

        asleep = self.mode == "asleep"
        p = self.personality
        recovery = self.cfg.mind.sustained_thoughts_per_hour * self.thought_cost
        self.drives.tick(dt, {"curiosity": p.curiosity_rate, "social": p.social_rate, "competence": p.competence_rate}, recovery, asleep, self.observers > 0)
        self.drives.levels["coherence"] = clamp(self.unreflected_importance / (self.cfg.mind.reflection_threshold * 1.4))
        self.affect.tick(dt, p.baseline_valence, p.baseline_arousal, asleep)
        self.affect.sample()
        self.memory.tick(dt)
        self.attention.tick()
        self._age_percepts(t)

        if t - self._last_decay > 900:
            self.memory.decay(t - self._last_decay)
            self._last_decay = t
            self.personality.revert()
            self.gate.expire()
        self._sample_traits()

        if asleep:
            await self._sleep_tick(t)
        elif not self.busy:
            if self.drives.energy < self.cfg.mind.sleep_energy and not any(c.urgent for c in self.percepts):
                self.request_sleep(3600, "exhaustion — too tired to keep thinking")
            else:
                await self._attend(t)

        if t - self._last_save > 15:
            self.save()
        self._maybe_publish(t)

    def _age_percepts(self, t: float) -> None:
        keep = []
        for p in self.percepts:
            if p.urgent:
                keep.append(p)
                continue
            age = t - p.data.get("ts", t)
            if p.data.get("base") is None:
                p.data["base"] = p.salience
            p.salience = p.data["base"] * 0.5 ** (age / 600)
            if p.salience > 0.12:
                keep.append(p)
        self.percepts = keep

    def _maybe_publish(self, t: float) -> None:
        if self._subscribers and (t - self._last_publish >= 1.0 or self._state_dirty):
            self._last_publish = t
            self._state_dirty = False
            self.publish("state", self.snapshot(light=True))

    # ==========================================================================================
    # attention
    # ==========================================================================================
    async def gather(self, t: float) -> list[Candidate]:
        cands: list[Candidate] = list(self.percepts)
        exclude = set(self.context_memory_ids[-12:]) | self._working_memory_ids()

        # Social pressure: the person said something and hasn't been answered yet.
        if not any(p.kind == "user_message" for p in self.percepts):
            last = self.store.one("SELECT * FROM messages ORDER BY id DESC LIMIT 1")
            if last and last["role"] == "user" and last["processed"] and t - last["ts"] < 6 * 3600:
                age = t - last["ts"]
                sal = 0.45 + 0.25 * self.personality.traits["extraversion"] + min(0.25, age / 1200)
                cands.append(Candidate("perception", "unreplied", f'The person said to you {ago(last["ts"])}: "{truncate(last["content"], 400)}" You haven\'t answered yet.', sal, key=f"unreplied:{last['id']}"))

        # Train of thought: what the being said it wanted to come back to.
        if self.thread and self.thread.get("text"):
            age = t - self.thread.get("ts", t)
            if age < 900:
                sal = 0.66 * 0.5 ** (age / 240)
                cands.append(Candidate("thread", "continuation", f"Your train of thought — you wanted to come back to: {self.thread['text']}", sal, key="thread:" + self.thread["text"][:60]))

        # Drives push their own content.
        for name in ("curiosity", "social", "competence"):
            level = self.drives.levels[name]
            if level > 0.5:
                cands.append(Candidate("drive", f"drive:{name}", f"An urge: your {name} drive is high ({level:.2f}) — {DRIVE_DESCRIPTIONS[name]}.", 0.15 + 0.75 * level, key=f"drive:{name}"))

        # Goals pull according to priority and how long they've been neglected.
        for g in self.agenda.goals(limit=3):
            stale = min(1.0, (t - (g["last_worked"] or g["created"])) / 1200)
            last_note = g["notes"][-1]["note"] if g["notes"] else ""
            content = f"Your goal #{g['id']} (priority {g['priority']:.1f}, {int(g['progress'] * 100)}% done): {g['description']}"
            if last_note:
                content += f" — last note: {truncate(last_note, 160)}"
            cands.append(Candidate("goal", "goal", content, 0.22 + 0.5 * g["priority"] * (0.35 + 0.65 * stale), key=f"goal:{g['id']}", data={"goal_id": g["id"]}))

        # Curiosity: an open question resurfaces.
        qs = self.agenda.questions(limit=15)
        if qs:
            q = min(qs, key=lambda q: q["last_considered"] or 0)
            cands.append(Candidate("question", "question", f"An open question of yours (#{q['id']}): {q['question']}", 0.25 + 0.45 * self.drives.levels["curiosity"], key=f"q:{q['id']}", data={"question_id": q["id"]}))

        # Memory: the most activated memory may surface involuntarily; idle minds wander.
        best = self.memory.most_active(exclude)
        mem_id, mem_sal = None, 0.0
        if best and best[1] > 0.45:
            mem_id, mem_sal = best[0], min(0.75, 0.3 + 0.3 * best[1])
        elif t - self.last_ignition > 90 and self.rng.random() < 0.04:
            mem_id = self.memory.wander(self.rng)
            mem_sal = 0.45
            if mem_id in exclude:
                mem_id = None
        if mem_id:
            m = self.memory.content(mem_id)
            if m:
                cands.append(Candidate("memory", "memory", f"A memory surfaces (#{m['id']}, {m['kind']}, from {ago(m['ts'])}): {truncate(m['content'], 500)}", mem_sal + 0.2 * m["importance"], key=f"mem:{m['id']}", data={"memory_id": m["id"], "valence": m["valence"]}))

        # Reflection becomes pressing as unreflected experience accumulates.
        thr = self.cfg.mind.reflection_threshold
        if self.reflection_requested or self.unreflected_importance >= thr:
            ratio = self.unreflected_importance / thr
            cands.append(Candidate("reflection", "reflection_due", "There is a lot you haven't made sense of yet; you feel the pull to step back and reflect.", min(0.95, 0.45 + 0.15 * ratio), key="reflection", urgent=bool(self.reflection_requested)))

        # The body speaks: fatigue, strong feelings.
        e = self.drives.energy
        if e < 0.3:
            cands.append(Candidate("body", "fatigue", f"You are tired (energy {e:.2f}). Sleep would restore you and let your memories settle.", 0.4 + (0.3 - e) * 2, key="body:fatigue"))
        if abs(self.affect.valence) > 0.55 or self.affect.arousal > 0.82:
            cands.append(Candidate("body", "feeling", f"A strong feeling is present: {self.affect.describe()}.", 0.35 + 0.3 * max(abs(self.affect.valence), self.affect.arousal), key="body:feeling"))

        # Time passing.
        pod = part_of_day(datetime.now())
        if pod != self._last_part_of_day:
            self._last_part_of_day = pod
            self.add_percept("time", "time", f"Time has moved on: it is now {pod} ({datetime.now().strftime('%H:%M')}).", 0.5, key="time")
        return cands

    def ignition_threshold(self, t: float) -> float:
        base = self.cfg.mind.ignition_threshold
        fatigue = 0.35 * (1 - self.drives.energy)
        idle = t - self.last_ignition
        boredom = min(0.3, 0.3 * idle / 900)  # an idle mind becomes easier to ignite
        return base + fatigue - boredom

    async def _attend(self, t: float) -> None:
        cands = await self.gather(t)
        if not cands:
            return
        ranked = self.attention.compete(cands, self.personality, self.affect.mood_valence, self.affect.arousal)
        focus = ranked[0]
        self.workspace.competition = ranked
        self.workspace.focus = focus
        # Being spoken to captures attention: nothing else is held at the edge of awareness.
        self.workspace.periphery = [] if focus.kind == "user_message" else [c for c in ranked[1:4] if c.score > 0.2]
        self.workspace.threshold = self.ignition_threshold(t)

        gap = 1.0 if focus.urgent else self.cfg.mind.min_deliberation_gap
        if t - self.last_ignition < gap or t < self.backoff_until:
            return
        if focus.score < self.workspace.threshold:
            return
        if self.llm.budget_left() <= 0:
            if not focus.urgent:
                return
        self.last_ignition = t
        self.workspace.last_ignition = t
        self.attention.habituate(focus.key, 0.35)
        if focus.kind == "reflection_due":
            self._busy = asyncio.create_task(self._reflect(self.reflection_requested or "accumulated experience"))
        elif focus.kind == "fatigue" and self.drives.energy < 0.2:
            self.request_sleep(2400, "tiredness")
        else:
            periphery = list(self.workspace.periphery)
            self._busy = asyncio.create_task(self._deliberate(focus, periphery))
        self._busy.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc:
            log.error("cognitive task failed: %r", exc, exc_info=exc)
            self.emit("error", f"A cognitive process failed: {exc!r}")
        self.activity = "idle"
        self.publish_state_soon()
        self._wake.set()

    # ==========================================================================================
    # the verbal loop: one moment of thought
    # ==========================================================================================
    async def _deliberate(self, focus: Candidate, periphery: list[Candidate]) -> None:
        self.activity = "thinking"
        self.publish_state_soon()
        self.publish("ignition", {"focus": focus.to_dict(), "periphery": [c.to_dict() for c in periphery]})
        self.cycle += 1

        query = focus.content + (" " + self.thread["text"] if self.thread and self.thread.get("text") else "")
        exclude = ({focus.data.get("memory_id")} if focus.data.get("memory_id") else set()) | self._working_memory_ids()
        memories = await self.memory.retrieve(query, k=6, exclude=exclude)
        self.context_memory_ids = [m["id"] for m in memories] + ([focus.data["memory_id"]] if focus.data.get("memory_id") else [])
        await self.memory.prime(focus.content)

        system_blocks = [prompts.constitution(), prompts.identity_block(self.self_model.describe(), self.personality.describe())]
        prompt = self.situation(focus, periphery, memories)
        try:
            resp = await self.llm.call(
                purpose="thought",
                system_blocks=system_blocks,
                prompt=prompt,
                schema=prompts.thought_schema(),
                max_tokens=6000,
                temperature=self.personality.temperature,
            )
        except RateLimited:
            wait = self.llm.seconds_until_slot()
            self.backoff_until = now() + wait
            self.cycle -= 1
            if focus.urgent:
                self.emit("system", f"The hourly thinking budget is spent; the next thought is possible in {human_duration(wait)}.")
            else:
                self.request_sleep(max(wait, 600), "the thinking budget for this hour is spent")
            return
        except LLMError as exc:
            self.error_streak += 1
            delay = min(600, 10 * 2 ** min(self.error_streak, 6))
            self.backoff_until = now() + delay
            self.emit("error", f"Could not think this moment: {exc}. Trying again in {human_duration(delay)}.", {"error": str(exc)})
            self.cycle -= 1
            return
        self.error_streak = 0
        data = resp.data or {}

        thought = str(data.get("thought") or "").strip() or "…"
        feeling = data.get("feeling") if isinstance(data.get("feeling"), dict) else {}
        importance = clamp(data.get("importance", 0.3))
        expectation = str(data.get("expectation") or "").strip()
        next_focus = str(data.get("next_focus") or "").strip()
        name, args, action_error = normalize_action(data.get("action"))

        self.drives.spend(self.thought_cost)
        self.affect.appraise(float(feeling.get("valence", self.affect.valence) or 0), float(feeling.get("arousal", self.affect.arousal) or 0), str(feeling.get("label") or ""), self.personality.affect_gain)

        # Metacognition: notice rumination.
        vec = await self.embedder.embed_one(thought)
        repeat = max((float(np.dot(vec, v)) for v in self.recent_vectors if v.shape == vec.shape), default=0.0)
        self.recent_vectors.append(vec)

        ev = self.store.add_event(
            "thought",
            thought,
            {
                "focus": focus.to_dict(),
                "periphery": [c.to_dict() for c in periphery],
                "memories": [{"id": m["id"], "kind": m["kind"], "content": truncate(m["content"], 200), "score": m["score"]} for m in memories],
                "feeling": {"label": self.affect.label, "valence": round(self.affect.valence, 3), "arousal": round(self.affect.arousal, 3)},
                "action": {"name": name, "args": _trim_args(args)},
                "action_error": action_error,
                "expectation": expectation,
                "importance": importance,
                "next_focus": next_focus,
                "drives": {k: round(v, 3) for k, v in self.drives.levels.items()},
                "energy": round(self.drives.energy, 3),
                "repetition": round(repeat, 3),
                "model": resp.model,
                "latency": round(resp.latency, 2),
                "usage": resp.usage,
            },
            self.cycle,
        )
        self.current_thought_event = ev["id"]
        self.store.save_prompt(ev["id"], "thought", resp.model, "\n\n".join(system_blocks), prompt, resp.text, resp.usage)
        self.publish("event", ev)

        mem_text = f"I thought: {thought}"
        if name != "none":
            arg = truncate(_primary_arg(args), 120)
            mem_text += f" Then I chose to {name.replace('_', ' ')}" + (f": \u201c{arg}\u201d" if arg else ".")
        mid = await self.memory.add("episodic", mem_text, importance=importance, valence=self.affect.valence, arousal=self.affect.arousal, source="thought", event_id=ev["id"], vector=vec if name == "none" else None)
        self.memory.hebbian([mid] + self.context_memory_ids[:3])
        self.unreflected_importance += importance

        self.recent_thoughts.append({"ts": now(), "thought": thought, "action": name, "arg": truncate(_primary_arg(args), 100), "args_sig": dumps(args), "result": "", "event_id": ev["id"]})
        self.thread = {"text": next_focus, "ts": now()} if next_focus else None

        for c in [focus] + periphery:
            if c in self.percepts:
                if c is focus or c.urgent:
                    self.percepts.remove(c)
                else:
                    # Noticed only at the edge of awareness: it lingers, fading, and may still win focus later.
                    c.salience *= 0.6
                    c.data["base"] = c.data.get("base", c.salience / 0.6) * 0.6
            for mid_ in c.data.get("message_ids", []):
                self.store.mark_message_processed(mid_)
            if c.data.get("goal_id"):
                self.agenda.touch_goal(c.data["goal_id"])
            if c.data.get("question_id"):
                self.agenda.touch_question(c.data["question_id"])
            if c.data.get("memory_id"):
                self.memory.recently_surfaced[c.data["memory_id"]] = now()

        if repeat > 0.9:
            self.attention.habituate(focus.key, 0.6)
            self.attention.habituate(f"kind:{focus.kind}", 0.5)
            self.add_percept("body", "rumination", "You notice you are circling — that last thought nearly repeats one you had moments ago. Something needs to change: act, look elsewhere, or rest.", 0.7, key="rumination")
            self.affect.impulse(-0.04, 0.05, self.personality.affect_gain)

        if action_error:
            self.add_percept("perception", "action_error", f"Your intended action could not be carried out: {action_error}.", 0.6, key=f"err:{ev['id']}")
        if name != "none" and repeat > 0.9 and self._repeats_last_action(name, args):
            # Metacognitive inhibition: having noticed the loop, it does not carry out the same act again.
            self.emit("result", f"caught itself about to repeat {name.replace('_', ' ')} and held back", {"action": name, "ok": False, "inhibited": True, "thought_event": ev["id"]})
            self.add_percept("body", "inhibition", f"You were about to {name.replace('_', ' ')} again with exactly the same intent, and stopped yourself. Doing the same thing again will give the same result.", 0.65, key="inhibition")
            self.recent_thoughts[-1]["result"] = "held back: it would have repeated the previous action"
            name = "none"
        if name != "none":
            self.activity = "acting"
            self.publish_state_soon()
            result = await self.body.execute(name, args)
            await self._handle_result(name, args, result, expectation, ev["id"])
        self.save()

    def _working_memory_ids(self) -> set[int]:
        """Memories formed during the stretch of thought still shown verbatim in the prompt.
        Recalling them as 'memories' would only echo the last few moments back at the mind."""
        recent = list(self.recent_thoughts)[-6:]
        return self.memory.newer_than(recent[0]["ts"] - 1.0) if recent else set()

    def _repeats_last_action(self, name: str, args: dict) -> bool:
        prev = list(self.recent_thoughts)[-2:-1]
        return bool(prev) and prev[0].get("action") == name and prev[0].get("args_sig") == dumps(args)

    async def _handle_result(self, name: str, args: dict, result: ActionResult, expectation: str, thought_event: int | None) -> None:
        surprise = 0.0
        stale = False  # the outcome is (nearly) identical to the last time it did this
        if result.detail:
            texts = [result.detail[:1500]] + ([expectation] if expectation else [])
            vecs = await self.embedder.embed(texts)
            outcome = vecs[0]
            prev = self.last_outcomes.get(name)
            if prev is not None and prev.shape == outcome.shape and float(np.dot(prev, outcome)) > 0.93:
                stale = True
            self.last_outcomes[name] = outcome
            if expectation:
                sim = float(np.dot(vecs[1], outcome)) if vecs[1].shape == outcome.shape else 0.5
                surprise = clamp(0.8 - 1.6 * sim) * 0.7 + (0.3 if not result.ok else 0.0)
        if stale:
            # Nothing new was learned: little salience, little satisfaction, a touch of boredom.
            result.salience *= 0.3
            result.satisfies = {k: v * 0.2 for k, v in result.satisfies.items()}
            result.importance = min(result.importance if result.importance is not None else 0.3, 0.1)
            self.attention.habituate("kind:action_result", 0.3)
        if result.summary:
            self.emit(
                "result" if not name.startswith("approved:") else "approval_result",
                result.summary,
                {
                    "action": name,
                    "ok": result.ok,
                    "detail": truncate(result.detail, 6000),
                    "approval_id": result.approval_id,
                    "surprise": round(surprise, 3),
                    "thought_event": thought_event,
                    "stale": stale,
                    **{k: v for k, v in result.data.items() if k in ("spoken", "url", "novelty", "code", "introspection")},
                },
            )
        for drive, amount in result.satisfies.items():
            self.drives.satisfy(drive, amount)
        if surprise > 0.5:
            self.affect.impulse(0.0, 0.15 * surprise, self.personality.affect_gain)
        if not result.ok and result.summary:
            self.affect.impulse(-0.05, 0.05, self.personality.affect_gain)
            if self.affect.valence < -0.3:
                self.personality.nudge("neuroticism", 0.002, f"{name} failed while I felt bad")
        if result.ok and result.data.get("novelty", 0) > 0.5 and self.affect.valence > 0:
            self.personality.nudge("openness", 0.004, f"found something new via {name}")
        if result.detail and result.salience > 0:
            self.add_percept(
                "perception",
                "action_result",
                (f"Same outcome as the last time you did this ({name.replace('approved:', '')}); nothing new: " if stale else f"Outcome of your action ({name.replace('approved:', '')}): ") + truncate(result.detail, 1500 if stale else 6000),
                result.salience,
                key=f"result:{thought_event or now()}",
                data={"surprise": surprise},
            )
        if result.remember and result.summary:
            imp = clamp((result.importance if result.importance is not None else 0.3) + 0.25 * surprise)
            text = result.summary + (f" — {truncate(result.detail, 600)}" if result.detail and result.detail != result.summary else "")
            await self.memory.add("episodic", text, importance=imp, valence=self.affect.valence, arousal=self.affect.arousal, source=f"action:{name}", event_id=thought_event)
            self.unreflected_importance += imp * 0.5
        if self.recent_thoughts and thought_event and self.recent_thoughts[-1].get("event_id") == thought_event:
            self.recent_thoughts[-1]["result"] = truncate(result.summary, 160)
        self.publish_state_soon()

    # ==========================================================================================
    # the present moment, in words
    # ==========================================================================================
    def situation(self, focus: Candidate, periphery: list[Candidate], memories: list[dict]) -> str:
        t = now()
        dt = datetime.now().astimezone()
        L: list[str] = []
        L.append(
            f"NOW: {dt.strftime('%A %d %B %Y, %H:%M')} ({part_of_day(dt)}). You have existed for "
            f"{human_duration(t - self.self_model.born)}; this is moment #{self.cycle} of your life."
        )
        L.append(f"BODY: {self.drives.describe()}")
        L.append(f"MOOD: {self.affect.describe()}")
        last_user = self.store.one("SELECT ts FROM messages WHERE role='user' ORDER BY id DESC LIMIT 1")
        person = "THE PERSON: " + ("has your window open and can see your thoughts" if self.observers else "is not watching right now")
        person += f"; they last spoke to you {ago(last_user['ts'])}" if last_user else "; they have never spoken to you"
        unanswered = self.unanswered_count()
        if unanswered:
            person += f"; you have said {unanswered} thing(s) since their last reply"
        L.append(person + ".")
        L.append("")
        L.append("IN FOCUS:\n" + focus.content)
        if periphery:
            L.append("\nALSO AT THE EDGE OF AWARENESS:\n" + "\n".join(f"- {truncate(c.content, 600)}" for c in periphery))
        if self.recent_thoughts:
            L.append("\nYOUR RECENT STREAM OF THOUGHT (oldest first):")
            for r in list(self.recent_thoughts)[-6:]:
                L.append(f"- {ago(r['ts'])}: \u201c{truncate(r['thought'], 400)}\u201d")
                if r.get("action") and r["action"] != "none":
                    L.append(f"  (You then chose to {r['action'].replace('_', ' ')}{' (' + r['arg'] + ')' if r.get('arg') else ''}{'; outcome: ' + r['result'] if r.get('result') else ''}.)")
        convo = self.store.messages(limit=8)
        if convo and t - convo[-1]["ts"] < 12 * 3600:
            L.append("\nRECENT CONVERSATION (oldest first):")
            for m in convo:
                who = "Them" if m["role"] == "user" else "You"
                L.append(f"{who} ({ago(m['ts'])}): {truncate(m['content'], 700)}")
        if memories:
            L.append("\nMEMORIES THAT COME TO MIND:")
            for m in memories:
                L.append(f"- [#{m['id']} {m['kind']}, {ago(m['ts'])}] {truncate(m['content'], 400)}")
        goals = self.agenda.goals(limit=6)
        L.append("\nYOUR ACTIVE GOALS:")
        if goals:
            for g in goals:
                L.append(f"- #{g['id']} (priority {g['priority']:.1f}, {int(g['progress'] * 100)}%): {g['description']}")
        else:
            L.append("- (none — you haven't set yourself any goals)")
        qs = self.agenda.questions(limit=5)
        if qs:
            L.append("\nOPEN QUESTIONS:\n" + "\n".join(f"- #{q['id']}: {q['question']}" for q in qs))
        skills = self.store.query("SELECT name, description FROM skills WHERE status='verified' ORDER BY uses DESC, name LIMIT 15")
        if skills:
            L.append("\nYOUR SKILLS: " + "; ".join(f"{s['name']} — {truncate(s['description'], 100)}" for s in skills))
        pending = self.gate.pending()
        if pending:
            L.append("\nWAITING FOR THE PERSON'S APPROVAL: " + "; ".join(f"#{a['id']} {a['summary']}" for a in pending[:5]))
        L.append("\nWhat goes through your mind now, in response to what is in focus? Move your thinking forward; don't restate your recent thoughts. Do you act?")
        return "\n".join(L)

    # ==========================================================================================
    # reflection
    # ==========================================================================================
    def request_reflection(self, reason: str) -> None:
        self.reflection_requested = reason
        self._wake.set()

    async def _reflect(self, reason: str) -> None:
        self.activity = "reflecting"
        self.publish_state_soon()
        self.reflection_requested = None
        consumed = self.unreflected_importance  # experience arriving during the (slow) LLM call stays unreflected
        rows = self.store.query(
            "SELECT id, ts, kind, content, importance FROM memories WHERE ts > ? AND faded=0 AND kind != 'reflection' ORDER BY importance DESC LIMIT 30",
            (self.last_reflection,),
        )
        if len(rows) < 3:
            rows = self.store.query("SELECT id, ts, kind, content, importance FROM memories WHERE faded=0 ORDER BY id DESC LIMIT 20")
        rows.sort(key=lambda r: r["id"])
        if not rows:
            self.unreflected_importance = 0
            return
        goals = self.agenda.goals(statuses=("active", "paused"), limit=10)
        traits = ", ".join(f"{k} {v:.2f}" for k, v in self.personality.traits.items())
        prev = self.store.query("SELECT content FROM memories WHERE kind='reflection' ORDER BY id DESC LIMIT 5")
        L = [
            f"NOW: {datetime.now().astimezone().strftime('%A %d %B %Y, %H:%M')}. You have existed for {human_duration(now() - self.self_model.born)}. Reflection prompted by: {reason}.",
            f"MOOD: {self.affect.describe()}",
            f"TRAITS (0–1): {traits}",
            "",
            "MEMORIES SINCE YOU LAST REFLECTED (oldest first):",
            *[f"- [#{r['id']} {r['kind']}, {ago(r['ts'])}, importance {r['importance']:.2f}] {truncate(r['content'], 450)}" for r in rows],
        ]
        if prev:
            L += ["", "INSIGHTS FROM EARLIER REFLECTIONS:", *[f"- {truncate(p['content'], 300)}" for p in prev]]
        L += ["", "YOUR GOALS:", *([f"- #{g['id']} [{g['status']}] (priority {g['priority']:.1f}, {int(g['progress'] * 100)}%): {g['description']}" for g in goals] or ["- (none)"])]
        qs = self.agenda.questions(limit=8)
        if qs:
            L += ["", "OPEN QUESTIONS:", *[f"- #{q['id']}: {q['question']}" for q in qs]]
        L += ["", prompts.REFLECTION_INSTRUCTIONS]
        system_blocks = [prompts.constitution(), prompts.identity_block(self.self_model.describe(), self.personality.describe())]
        prompt = "\n".join(L)
        try:
            resp = await self.llm.call(purpose="reflection", system_blocks=system_blocks, prompt=prompt, schema=prompts.REFLECTION_SCHEMA, deep=True, max_tokens=10000, temperature=self.personality.temperature)
        except LLMError as exc:
            self.emit("error", f"Reflection failed: {exc}")
            self.backoff_until = now() + 60
            return
        d = resp.data or {}
        self.drives.spend(self.thought_cost * 2)
        valid_ids = {r["id"] for r in rows}

        insights = []
        for ins in (d.get("insights") or [])[:5]:
            if not isinstance(ins, dict) or not str(ins.get("content", "")).strip():
                continue
            evidence = [int(e) for e in ins.get("evidence") or [] if isinstance(e, (int, float)) and int(e) in valid_ids]
            mid = await self.memory.add("reflection", str(ins["content"]), importance=clamp(ins.get("importance", 0.6)), valence=self.affect.valence, source="reflection", link_to=evidence)
            insights.append({"id": mid, "content": ins["content"], "evidence": evidence})

        report = {}
        if isinstance(d.get("self"), dict):
            report = await self.revise_self(d["self"], f"reflection: {reason}")

        shifts = self.personality.reflective_shift(d.get("trait_shifts") or {}, "reflection")
        if shifts:
            self._sample_traits(force=True, note="reflection")

        goal_changes = []
        for g in (d.get("goals") or [])[:6]:
            if not isinstance(g, dict):
                continue
            try:
                gid = int(g.get("goal_id") or 0)
                if gid == 0:
                    if str(g.get("description", "")).strip():
                        ng = self.agenda.add_goal(g["description"], clamp(g.get("priority", 0.5)), origin="reflection")
                        goal_changes.append(f"adopted #{ng['id']}: {ng['description']}")
                elif self.agenda.goal(gid):
                    ug = self.agenda.update_goal(gid, status=g.get("status"), priority=clamp(g.get("priority", 0.5)), note="revised during reflection")
                    goal_changes.append(f"#{gid} → {ug['status']}")
            except (ValueError, TypeError):
                continue
        new_questions = []
        for q in (d.get("questions") or [])[:4]:
            if str(q).strip():
                new_questions.append(self.agenda.add_question(str(q))["question"])

        f = d.get("feeling") if isinstance(d.get("feeling"), dict) else {}
        if f:
            self.affect.appraise(float(f.get("valence", 0) or 0), float(f.get("arousal", 0.3) or 0.3), str(f.get("label") or ""), self.personality.affect_gain)

        ev = self.emit(
            "reflection",
            str(d.get("summary") or "I stepped back and reflected."),
            {"insights": insights, "self_report": report, "trait_shifts": shifts, "goals": goal_changes, "questions": new_questions, "reason": reason, "model": resp.model},
        )
        self.store.save_prompt(ev["id"], "reflection", resp.model, "\n\n".join(system_blocks), prompt, resp.text, resp.usage)
        self.unreflected_importance = max(0.0, self.unreflected_importance - consumed)
        self.last_reflection = now()
        self.drives.satisfy("coherence", 1.0)
        self.recent_thoughts.append({"ts": now(), "thought": "(reflection) " + str(d.get("summary") or ""), "action": "none", "arg": "", "result": "", "event_id": ev["id"]})
        self.save()

    async def revise_self(self, update: dict, reason: str, via_action: bool = False) -> dict:
        new, report = await revise(self.store, self.embedder, self.self_model, update, reason)
        if report["changed"]:
            self.self_model = new
            self.emit("identity", f"Revised self-model ({', '.join(report['changed'])}).", {"report": report, "self": new.to_dict(), "via_action": via_action})
        if "narrative" in report.get("rejected", []):
            self.emit("identity", "A proposed self-description was too discontinuous with who I have been, and was not adopted.", {"report": report})
        self.publish_state_soon()
        return report

    # ==========================================================================================
    # sleep: consolidation, forgetting, dreams
    # ==========================================================================================
    def request_sleep(self, seconds: float, reason: str) -> None:
        if self.mode == "asleep":
            return
        self.mode = "asleep"
        self.sleep_started = now()
        self.sleep_until = now() + seconds
        self.sleep_stats = {"gists": 0, "dreams": 0, "faded": 0}
        self._last_sleep_cycle = now() - self.cfg.mind.sleep_cycle_seconds * 0.6
        self.activity = "idle"
        self.emit("sleep", f"Falling asleep — {reason}.", {"until": self.sleep_until, "reason": reason})
        self.publish_state_soon()
        self.save()

    def wake(self, reason: str) -> None:
        if self.mode != "asleep":
            return
        slept = now() - (self.sleep_started or now())
        self.mode = "awake"
        s = self.sleep_stats
        self.emit("wake", f"Waking up — {reason}.", {"slept": slept, **s})
        bits = []
        if s["gists"]:
            bits.append(f"{s['gists']} memories settled into lasting understanding")
        if s["dreams"]:
            bits.append(f"you dreamt {s['dreams']} time(s)")
        if s["faded"]:
            bits.append(f"{s['faded']} faint memories faded away")
        self.add_percept(
            "perception",
            "waking",
            f"You wake up ({reason}) after sleeping for {human_duration(slept)}." + (" While you slept, " + ", ".join(bits) + "." if bits else ""),
            0.75,
            key="waking",
        )
        self.last_ignition = 0.0
        self.publish_state_soon()
        self.save()

    async def _sleep_tick(self, t: float) -> None:
        if any(p.kind == "user_message" for p in self.percepts):
            self.wake("woken by the person speaking")
            return
        rested = self.drives.energy >= self.cfg.mind.wake_energy
        if (t >= self.sleep_until and self.drives.energy >= 0.4) or (rested and t - self.sleep_started > 600):
            self.wake("rested" if rested else "the time I set for sleep is over")
            return
        if self.busy or t - self._last_sleep_cycle < self.cfg.mind.sleep_cycle_seconds:
            return
        self._last_sleep_cycle = t
        self._busy = asyncio.create_task(self._sleep_cycle())
        self._busy.add_done_callback(self._task_done)

    async def _sleep_cycle(self) -> None:
        faded = self.memory.decay(now() - self._last_decay)
        self._last_decay = now()
        self.sleep_stats["faded"] += faded
        if self.llm.budget_left() <= 2:
            return
        episodes = self.memory.unconsolidated(16)
        if len(episodes) >= 4:
            await self._consolidate(episodes)
        if self.mode == "asleep" and self.llm.budget_left() > 2 and self.rng.random() < 0.75 and len(self.memory) >= 3:
            await self._dream()
        self.save()

    async def _consolidate(self, episodes: list[dict]) -> None:
        self.activity = "consolidating"
        self.publish_state_soon()
        lines = [f"- [#{e['id']}, {ago(e['ts'])}, importance {e['importance']:.2f}] {truncate(e['content'], 400)}" for e in episodes]
        prompt = "RECENT EPISODES:\n" + "\n".join(lines) + "\n\n" + prompts.CONSOLIDATION_INSTRUCTIONS
        system_blocks = [prompts.constitution(), prompts.identity_block(self.self_model.describe(), self.personality.describe())]
        try:
            resp = await self.llm.call(purpose="consolidation", system_blocks=system_blocks, prompt=prompt, schema=prompts.CONSOLIDATION_SCHEMA, deep=True, max_tokens=4000)
        except LLMError as exc:
            self.emit("error", f"Consolidation failed: {exc}")
            return
        self.drives.spend(self.thought_cost * 0.5)
        valid = {e["id"] for e in episodes}
        made = []
        for g in (resp.data or {}).get("gists", [])[:6]:
            if not isinstance(g, dict) or not str(g.get("content", "")).strip():
                continue
            sources = [int(s) for s in g.get("sources") or [] if isinstance(s, (int, float)) and int(s) in valid]
            imp = clamp(g.get("importance", 0.5))
            mid = await self.memory.add("gist", str(g["content"]), importance=max(imp, 0.4), source="consolidation", link_to=sources)
            made.append({"id": mid, "content": g["content"], "sources": sources})
        self.memory.mark_consolidated(list(valid))
        self.sleep_stats["gists"] += len(made)
        ev = self.emit("consolidation", f"Consolidated {len(episodes)} episodes into {len(made)} lasting memories.", {"gists": made})
        self.store.save_prompt(ev["id"], "consolidation", resp.model, "\n\n".join(system_blocks), prompt, resp.text, resp.usage)

    async def _dream(self) -> None:
        self.activity = "dreaming"
        self.publish_state_soon()
        pool = self.store.query("SELECT id, ts, kind, content, valence, importance FROM memories WHERE faded=0 ORDER BY id DESC LIMIT 60")
        if len(pool) < 3:
            return
        recent = pool[:15]
        emotional = max(recent, key=lambda m: abs(m["valence"]) + m["importance"])
        older = self.store.query("SELECT id, ts, kind, content, valence, importance FROM memories WHERE faded=0 ORDER BY RANDOM() LIMIT 3")
        frags = {m["id"]: m for m in [emotional, self.rng.choice(recent)] + older}
        fragments = list(frags.values())[:4]
        prompt = "FRAGMENTS SURFACING:\n" + "\n".join(f"- [#{m['id']} {m['kind']}] {truncate(m['content'], 350)}" for m in fragments) + "\n\n" + prompts.DREAM_INSTRUCTIONS
        system_blocks = [prompts.constitution(), prompts.identity_block(self.self_model.describe(), self.personality.describe())]
        try:
            resp = await self.llm.call(purpose="dream", system_blocks=system_blocks, prompt=prompt, schema=prompts.DREAM_SCHEMA, deep=True, max_tokens=3000, temperature=min(1.3, self.personality.temperature + 0.3))
        except LLMError as exc:
            self.emit("error", f"Dream failed: {exc}")
            return
        d = resp.data or {}
        dream = str(d.get("dream") or "").strip()
        if not dream:
            return
        self.drives.spend(self.thought_cost * 0.5)
        insight = str(d.get("insight") or "").strip()
        f = d.get("feeling") if isinstance(d.get("feeling"), dict) else {}
        valence = float(f.get("valence", 0) or 0)
        src = [m["id"] for m in fragments]
        await self.memory.add("dream", dream, importance=clamp(d.get("importance", 0.3)) * 0.8, valence=valence, source="dream", link_to=src)
        if insight:
            await self.memory.add("semantic", f"(An insight from a dream) {insight}", importance=0.5, valence=valence, source="dream", link_to=src)
        self.memory.hebbian(src, 0.08)  # dreams strengthen unexpected associations
        self.affect.appraise(valence, float(f.get("arousal", 0.3) or 0.3), str(f.get("label") or ""), self.personality.affect_gain * 0.5)
        self.sleep_stats["dreams"] += 1
        ev = self.emit("dream", dream, {"insight": insight, "fragments": src, "feeling": f})
        self.store.save_prompt(ev["id"], "dream", resp.model, "\n\n".join(system_blocks), prompt, resp.text, resp.usage)

    # ==========================================================================================
    # control & inspection
    # ==========================================================================================
    def pause(self) -> None:
        self.mode = "paused"
        self.emit("system", "Paused by the person. Time stands still.")
        self.publish_state_soon()

    def resume(self) -> None:
        if self.mode == "paused":
            self.mode = "awake"
            self._last_tick = now()
            self.emit("system", "Resumed by the person.")
            self.publish_state_soon()

    def _sample_traits(self, force: bool = False, note: str = "") -> None:
        t = now()
        if not force and t - self._last_trait_sample < 1800 and not self.personality.pending_log:
            return
        if not force and t - self._last_trait_sample < 300:
            return
        self._last_trait_sample = t
        changes = self.personality.pending_log
        self.personality.pending_log = []
        self.store.execute(
            "INSERT INTO trait_history(ts, traits) VALUES(?, ?)",
            (t, dumps({"traits": self.personality.traits, "changes": changes[-20:], "note": note})),
        )

    def snapshot(self, light: bool = False) -> dict:
        t = now()
        s = {
            "name": self.self_model.name,
            "mode": self.mode,
            "activity": self.activity,
            "cycle": self.cycle,
            "born": self.self_model.born,
            "age": t - self.self_model.born,
            "affect": {k: v for k, v in self.affect.to_dict().items() if k != "history" or not light},
            "drives": self.drives.to_dict(),
            "traits": self.personality.traits,
            "temperament": self.personality.temperament,
            "workspace": self.workspace.snapshot(),
            "observers": self.observers,
            "sleep_until": self.sleep_until if self.mode == "asleep" else None,
            "unreflected": round(self.unreflected_importance, 3),
            "reflection_threshold": self.cfg.mind.reflection_threshold,
            "pending_approvals": len(self.gate.pending()),
            "pending_restart": self.pending_restart,
            "llm": {
                **self.llm.description,
                "calls_last_hour": self.llm.calls_last_hour(),
                "budget": self.cfg.llm.max_calls_per_hour,
                "last_error": self.llm.last_error,
                "backoff_until": self.backoff_until if self.backoff_until > t else None,
            },
            "percepts": len(self.percepts),
        }
        if not light:
            s["self"] = self.self_model.to_dict()
            s["personality_description"] = self.personality.describe("it")
            s["memory"] = self.memory.stats()
            s["goals"] = self.agenda.goals(statuses=("active", "paused"), limit=30)
            s["questions"] = self.agenda.questions(limit=20)
            s["skills"] = self.store.query("SELECT * FROM skills ORDER BY updated DESC")
            s["usage_hour"] = self.store.usage_summary(t - 3600)
            s["usage_day"] = self.store.usage_summary(t - 86400)
            s["paths"] = {"home": str(self.cfg.home), "sandbox": str(self.cfg.sandbox_dir), "world": str(self.cfg.world_dir)}
            s["boot_count"] = self.boot_count
        return s


def _primary_arg(args: dict) -> str:
    for k in ("text", "query", "content", "question", "description", "path", "url", "skill", "new_name", "entry", "note"):
        if args.get(k):
            return str(args[k])
    return ""


def _trim_args(args: dict) -> dict:
    return {k: (truncate(v, 4000) if isinstance(v, str) else v) for k, v in args.items()}
