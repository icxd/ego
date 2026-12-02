"""Persistence. One SQLite file holds the entire life history of the being.

Everything the mind does is written here, which is what makes it inspectable: every
thought, perception, memory, goal, approval request and self-revision can be queried
later, from the UI or with any SQLite client.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable

from ego.util import dumps, now

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      REAL NOT NULL,
    kind    TEXT NOT NULL,
    content TEXT NOT NULL,
    data    TEXT,
    cycle   INTEGER
);
CREATE INDEX IF NOT EXISTS events_kind ON events(kind, id);

CREATE TABLE IF NOT EXISTS prompts (
    event_id INTEGER PRIMARY KEY,
    purpose  TEXT,
    model    TEXT,
    system   TEXT,
    prompt   TEXT,
    response TEXT,
    usage    TEXT
);

CREATE TABLE IF NOT EXISTS memories (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           REAL NOT NULL,
    kind         TEXT NOT NULL,
    content      TEXT NOT NULL,
    importance   REAL NOT NULL DEFAULT 0.3,
    valence      REAL NOT NULL DEFAULT 0,
    arousal      REAL NOT NULL DEFAULT 0,
    strength     REAL NOT NULL DEFAULT 1,
    access_count INTEGER NOT NULL DEFAULT 0,
    last_access  REAL,
    embedding    BLOB,
    tags         TEXT,
    source       TEXT,
    event_id     INTEGER,
    faded        INTEGER NOT NULL DEFAULT 0,
    consolidated INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS memories_kind ON memories(kind, id);

CREATE TABLE IF NOT EXISTS links (
    a       INTEGER NOT NULL,
    b       INTEGER NOT NULL,
    weight  REAL NOT NULL,
    kind    TEXT NOT NULL DEFAULT 'assoc',
    updated REAL NOT NULL,
    PRIMARY KEY (a, b)
);

CREATE TABLE IF NOT EXISTS goals (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created     REAL NOT NULL,
    updated     REAL NOT NULL,
    description TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'active',
    priority    REAL NOT NULL DEFAULT 0.5,
    parent_id   INTEGER,
    origin      TEXT NOT NULL DEFAULT 'self',
    progress    REAL NOT NULL DEFAULT 0,
    notes       TEXT NOT NULL DEFAULT '[]',
    last_worked REAL
);

CREATE TABLE IF NOT EXISTS questions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created         REAL NOT NULL,
    question        TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'open',
    answer          TEXT,
    last_considered REAL
);

CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         REAL NOT NULL,
    role       TEXT NOT NULL,
    content    TEXT NOT NULL,
    event_id   INTEGER,
    processed  INTEGER NOT NULL DEFAULT 0,
    solicited  INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS approvals (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    category    TEXT NOT NULL,
    action      TEXT NOT NULL,
    args        TEXT NOT NULL,
    reason      TEXT,
    summary     TEXT,
    detail      TEXT,
    status      TEXT NOT NULL DEFAULT 'pending',
    resolved_ts REAL,
    result      TEXT,
    handled     INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS allowlist (
    kind    TEXT NOT NULL,
    value   TEXT NOT NULL,
    created REAL NOT NULL,
    PRIMARY KEY (kind, value)
);

CREATE TABLE IF NOT EXISTS skills (
    name        TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    created     REAL NOT NULL,
    updated     REAL NOT NULL,
    status      TEXT NOT NULL,
    uses        INTEGER NOT NULL DEFAULT 0,
    last_result TEXT
);

CREATE TABLE IF NOT EXISTS self_history (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         REAL NOT NULL,
    self_json  TEXT NOT NULL,
    reason     TEXT,
    continuity REAL
);

CREATE TABLE IF NOT EXISTS trait_history (
    ts     REAL NOT NULL,
    traits TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_usage (
    ts            REAL NOT NULL,
    model         TEXT,
    purpose       TEXT,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    cache_read    INTEGER,
    latency       REAL,
    ok            INTEGER
);
"""

MAX_STORED_PROMPTS = 400


class Store:
    """Thin synchronous wrapper around SQLite. Calls are short; the event loop tolerates them."""

    def __init__(self, path: Path | str):
        self.path = str(path)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=OFF")
        self.conn.executescript(SCHEMA)

    # --- primitives ------------------------------------------------------------------
    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self.conn.execute(sql, tuple(params))

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, tuple(params)).fetchall()]

    def one(self, sql: str, params: Iterable[Any] = ()) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute(sql, tuple(params)).fetchone()
            return dict(row) if row else None

    def scalar(self, sql: str, params: Iterable[Any] = ()) -> Any:
        with self._lock:
            row = self.conn.execute(sql, tuple(params)).fetchone()
            return row[0] if row else None

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # --- meta / state ------------------------------------------------------------------
    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self.one("SELECT value FROM meta WHERE key=?", (key,))
        if not row:
            return default
        try:
            return json.loads(row["value"])
        except Exception:
            return default

    def set_meta(self, key: str, value: Any) -> None:
        self.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, dumps(value)),
        )

    # --- events ------------------------------------------------------------------------
    def add_event(self, kind: str, content: str, data: dict | None = None, cycle: int | None = None) -> dict:
        ts = now()
        cur = self.execute(
            "INSERT INTO events(ts, kind, content, data, cycle) VALUES(?,?,?,?,?)",
            (ts, kind, content, dumps(data or {}), cycle),
        )
        return {"id": cur.lastrowid, "ts": ts, "kind": kind, "content": content, "data": data or {}, "cycle": cycle}

    def update_event_data(self, event_id: int, data: dict) -> None:
        self.execute("UPDATE events SET data=? WHERE id=?", (dumps(data), event_id))

    def events(self, before: int | None = None, limit: int = 100, kinds: list[str] | None = None) -> list[dict]:
        sql = "SELECT * FROM events"
        cond, params = [], []
        if before:
            cond.append("id < ?")
            params.append(before)
        if kinds:
            cond.append(f"kind IN ({','.join('?' * len(kinds))})")
            params.extend(kinds)
        if cond:
            sql += " WHERE " + " AND ".join(cond)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        rows = self.query(sql, params)
        for r in rows:
            r["data"] = json.loads(r["data"] or "{}")
        return list(reversed(rows))

    def events_after(self, after_id: int, limit: int = 200) -> list[dict]:
        rows = self.query("SELECT * FROM events WHERE id > ? ORDER BY id ASC LIMIT ?", (after_id, limit))
        for r in rows:
            r["data"] = json.loads(r["data"] or "{}")
        return rows

    def event(self, event_id: int) -> dict | None:
        r = self.one("SELECT * FROM events WHERE id=?", (event_id,))
        if r:
            r["data"] = json.loads(r["data"] or "{}")
        return r

    # --- prompts (full LLM exchanges, for inspection) ------------------------------------
    def save_prompt(self, event_id: int, purpose: str, model: str, system: str, prompt: str, response: str, usage: dict) -> None:
        self.execute(
            "INSERT OR REPLACE INTO prompts(event_id, purpose, model, system, prompt, response, usage) VALUES(?,?,?,?,?,?,?)",
            (event_id, purpose, model, system, prompt, response, dumps(usage)),
        )
        self.execute(
            "DELETE FROM prompts WHERE event_id NOT IN (SELECT event_id FROM prompts ORDER BY event_id DESC LIMIT ?)",
            (MAX_STORED_PROMPTS,),
        )

    def prompt_for(self, event_id: int) -> dict | None:
        r = self.one("SELECT * FROM prompts WHERE event_id=?", (event_id,))
        if r:
            r["usage"] = json.loads(r["usage"] or "{}")
        return r

    # --- messages ----------------------------------------------------------------------
    def add_message(self, role: str, content: str, event_id: int | None = None, processed: bool = False, solicited: bool = True) -> dict:
        ts = now()
        cur = self.execute(
            "INSERT INTO messages(ts, role, content, event_id, processed, solicited) VALUES(?,?,?,?,?,?)",
            (ts, role, content, event_id, int(processed), int(solicited)),
        )
        return {"id": cur.lastrowid, "ts": ts, "role": role, "content": content, "event_id": event_id, "solicited": int(solicited)}

    def messages(self, limit: int = 50, before: int | None = None) -> list[dict]:
        if before:
            rows = self.query("SELECT * FROM messages WHERE id < ? ORDER BY id DESC LIMIT ?", (before, limit))
        else:
            rows = self.query("SELECT * FROM messages ORDER BY id DESC LIMIT ?", (limit,))
        return list(reversed(rows))

    def unprocessed_user_messages(self) -> list[dict]:
        return self.query("SELECT * FROM messages WHERE role='user' AND processed=0 ORDER BY id")

    def mark_message_processed(self, message_id: int) -> None:
        self.execute("UPDATE messages SET processed=1 WHERE id=?", (message_id,))

    # --- usage -----------------------------------------------------------------------
    def log_usage(self, model: str, purpose: str, usage: dict, latency: float, ok: bool) -> None:
        self.execute(
            "INSERT INTO llm_usage(ts, model, purpose, input_tokens, output_tokens, cache_read, latency, ok) VALUES(?,?,?,?,?,?,?,?)",
            (now(), model, purpose, usage.get("input_tokens", 0), usage.get("output_tokens", 0), usage.get("cache_read", 0), latency, int(ok)),
        )

    def calls_since(self, ts: float) -> int:
        return int(self.scalar("SELECT COUNT(*) FROM llm_usage WHERE ts >= ?", (ts,)) or 0)

    def usage_summary(self, since: float) -> dict:
        r = self.one(
            "SELECT COUNT(*) AS calls, COALESCE(SUM(input_tokens),0) AS input_tokens, COALESCE(SUM(output_tokens),0) AS output_tokens, "
            "COALESCE(SUM(cache_read),0) AS cache_read, COALESCE(AVG(latency),0) AS avg_latency FROM llm_usage WHERE ts >= ?",
            (since,),
        )
        return r or {}
