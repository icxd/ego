"""The permission gate: the being's agreement with the person it lives with.

Anything that reaches beyond the sandbox — the network, files elsewhere on the computer,
or the being's own source code — becomes an *approval request*. Requests are stored and
shown to the person; the being keeps living while it waits and learns the outcome as a
perception. Policies can be set to "deny" in the config to refuse a category outright.
"""

from __future__ import annotations

import json
from urllib.parse import urlparse

from ego.config import Config
from ego.store import Store
from ego.util import dumps, now

CATEGORIES = {
    "network": "Network access",
    "outside_read": "Read outside the sandbox",
    "outside_write": "Change files outside the sandbox",
    "self_modify": "Modify its own core code",
}


class PermissionGate:
    def __init__(self, cfg: Config, store: Store):
        self.cfg = cfg
        self.store = store

    def policy(self, category: str) -> str:
        return getattr(self.cfg.permissions, category, "ask")

    # --- network allowlist ------------------------------------------------------------
    def domain_allowed(self, url: str) -> bool:
        host = (urlparse(url).hostname or "").lower()
        if not host:
            return False
        allowed = {d.lower().lstrip(".") for d in self.cfg.permissions.allowed_domains}
        allowed |= {r["value"] for r in self.store.query("SELECT value FROM allowlist WHERE kind='domain'")}
        return any(host == d or host.endswith("." + d) for d in allowed)

    def allow_domain(self, url: str) -> str | None:
        host = (urlparse(url).hostname or "").lower()
        if host:
            self.store.execute("INSERT OR IGNORE INTO allowlist(kind, value, created) VALUES('domain', ?, ?)", (host, now()))
        return host or None

    # --- requests ---------------------------------------------------------------------
    def request(self, category: str, action: str, args: dict, reason: str, summary: str, detail: str = "") -> dict:
        dup = self.store.one(
            "SELECT * FROM approvals WHERE status='pending' AND action=? AND args=?", (action, dumps(args))
        )
        if dup:
            return self._row(dup)
        cur = self.store.execute(
            "INSERT INTO approvals(ts, category, action, args, reason, summary, detail, status) VALUES(?,?,?,?,?,?,?, 'pending')",
            (now(), category, action, dumps(args), reason, summary, detail),
        )
        return self.get(int(cur.lastrowid))

    def get(self, approval_id: int) -> dict | None:
        r = self.store.one("SELECT * FROM approvals WHERE id=?", (approval_id,))
        return self._row(r) if r else None

    def _row(self, r: dict) -> dict:
        r = dict(r)
        r["args"] = json.loads(r["args"] or "{}")
        r["category_label"] = CATEGORIES.get(r["category"], r["category"])
        return r

    def pending(self) -> list[dict]:
        return [self._row(r) for r in self.store.query("SELECT * FROM approvals WHERE status='pending' ORDER BY id")]

    def recent(self, limit: int = 40) -> list[dict]:
        return [self._row(r) for r in self.store.query("SELECT * FROM approvals ORDER BY id DESC LIMIT ?", (limit,))]

    def resolve(self, approval_id: int, decision: str) -> dict:
        a = self.get(approval_id)
        if not a:
            raise ValueError(f"no approval request #{approval_id}")
        if a["status"] != "pending":
            return a
        if decision not in ("approve", "always", "deny"):
            raise ValueError("decision must be approve, always or deny")
        status = "denied" if decision == "deny" else "approved"
        if decision == "always" and a["category"] == "network":
            self.allow_domain(a["args"].get("url", ""))
        self.store.execute("UPDATE approvals SET status=?, resolved_ts=? WHERE id=?", (status, now(), approval_id))
        return self.get(approval_id)

    def unhandled(self) -> list[dict]:
        return [self._row(r) for r in self.store.query("SELECT * FROM approvals WHERE status IN ('approved','denied') AND handled=0 ORDER BY id")]

    def mark_handled(self, approval_id: int, result: str) -> None:
        self.store.execute("UPDATE approvals SET handled=1, result=? WHERE id=?", (result[:4000], approval_id))

    def expire(self, max_age_hours: float = 72) -> int:
        cur = self.store.execute(
            "UPDATE approvals SET status='expired', handled=1 WHERE status='pending' AND ts < ?", (now() - max_age_hours * 3600,)
        )
        return cur.rowcount or 0
