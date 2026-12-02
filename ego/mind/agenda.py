"""Goals and open questions — the being's self-generated agenda.

Nobody assigns goals. They are created by the being when a drive, a conversation or a
reflection makes something worth pursuing, and they compete for attention according to
priority and staleness. Open questions are the raw material of curiosity.
"""

from __future__ import annotations

import json

from ego.store import Store
from ego.util import clamp, now, truncate

MAX_ACTIVE_GOALS = 7
GOAL_STATUSES = ("active", "paused", "completed", "abandoned")


class Agenda:
    def __init__(self, store: Store):
        self.store = store

    # --- goals ----------------------------------------------------------------------------
    def add_goal(self, description: str, priority: float = 0.5, parent_id: int | None = None, origin: str = "self") -> dict:
        description = truncate((description or "").strip(), 300)
        if not description:
            raise ValueError("a goal needs a description")
        dup = self.store.one(
            "SELECT id FROM goals WHERE status IN ('active','paused') AND lower(description)=lower(?)", (description,)
        )
        if dup:
            return self.goal(dup["id"])
        if parent_id and not self.goal(parent_id):
            parent_id = None
        t = now()
        cur = self.store.execute(
            "INSERT INTO goals(created, updated, description, status, priority, parent_id, origin, progress, notes, last_worked) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (t, t, description, "active", clamp(priority), parent_id or None, origin, 0.0, "[]", t),
        )
        self._enforce_capacity()
        return self.goal(int(cur.lastrowid))

    def _enforce_capacity(self) -> None:
        active = self.store.query("SELECT id FROM goals WHERE status='active' ORDER BY priority DESC, updated DESC")
        for g in active[MAX_ACTIVE_GOALS:]:
            self.store.execute("UPDATE goals SET status='paused', updated=? WHERE id=?", (now(), g["id"]))

    def update_goal(self, goal_id: int, status: str | None = None, progress: float | None = None, note: str | None = None, priority: float | None = None) -> dict:
        g = self.goal(goal_id)
        if not g:
            raise ValueError(f"no goal #{goal_id}")
        notes = g["notes"]
        if note:
            notes.append({"ts": now(), "note": truncate(note, 400)})
            notes = notes[-20:]
        new_status = status if status in GOAL_STATUSES else g["status"]
        new_progress = clamp(progress) if progress is not None else g["progress"]
        if new_status == "completed":
            new_progress = 1.0
        self.store.execute(
            "UPDATE goals SET status=?, progress=?, notes=?, priority=?, updated=?, last_worked=? WHERE id=?",
            (new_status, new_progress, json.dumps(notes), clamp(priority) if priority is not None else g["priority"], now(), now(), goal_id),
        )
        if new_status == "active":
            self._enforce_capacity()
        return self.goal(goal_id)

    def touch_goal(self, goal_id: int) -> None:
        self.store.execute("UPDATE goals SET last_worked=? WHERE id=?", (now(), goal_id))

    def goal(self, goal_id: int) -> dict | None:
        g = self.store.one("SELECT * FROM goals WHERE id=?", (goal_id,))
        if g:
            g["notes"] = json.loads(g["notes"] or "[]")
        return g

    def goals(self, statuses: tuple[str, ...] = ("active",), limit: int = 50) -> list[dict]:
        rows = self.store.query(
            f"SELECT * FROM goals WHERE status IN ({','.join('?' * len(statuses))}) ORDER BY priority DESC, updated DESC LIMIT ?",
            list(statuses) + [limit],
        )
        for g in rows:
            g["notes"] = json.loads(g["notes"] or "[]")
        return rows

    # --- questions --------------------------------------------------------------------------
    def add_question(self, question: str) -> dict:
        question = truncate((question or "").strip(), 300)
        if not question:
            raise ValueError("empty question")
        dup = self.store.one("SELECT * FROM questions WHERE status='open' AND lower(question)=lower(?)", (question,))
        if dup:
            return dup
        cur = self.store.execute("INSERT INTO questions(created, question, status) VALUES(?,?, 'open')", (now(), question))
        open_q = self.store.query("SELECT id FROM questions WHERE status='open' ORDER BY id DESC")
        for q in open_q[15:]:  # keep the curiosity queue bounded; the oldest are let go
            self.store.execute("UPDATE questions SET status='dropped' WHERE id=?", (q["id"],))
        return self.store.one("SELECT * FROM questions WHERE id=?", (cur.lastrowid,))

    def resolve_question(self, qid: int, answer: str, status: str = "answered") -> dict:
        q = self.store.one("SELECT * FROM questions WHERE id=?", (qid,))
        if not q:
            raise ValueError(f"no question #{qid}")
        self.store.execute("UPDATE questions SET status=?, answer=? WHERE id=?", (status, truncate(answer or "", 800), qid))
        return self.store.one("SELECT * FROM questions WHERE id=?", (qid,))

    def touch_question(self, qid: int) -> None:
        self.store.execute("UPDATE questions SET last_considered=? WHERE id=?", (now(), qid))

    def questions(self, status: str = "open", limit: int = 30) -> list[dict]:
        return self.store.query("SELECT * FROM questions WHERE status=? ORDER BY id DESC LIMIT ?", (status, limit))
