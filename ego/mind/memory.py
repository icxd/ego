"""Long-term memory: episodic, semantic and reflective, with association and forgetting.

Mechanisms (all non-verbal, running beneath the language model):

* **Retrieval** blends semantic relevance, recency, importance, strength and current
  activation (after Park et al., *Generative Agents*, 2023).
* **Spreading activation**: whatever is in focus activates related memories, and
  activation flows along association links. The most active memory may surface
  spontaneously — an involuntary recollection.
* **Hebbian association**: memories that are active together become linked
  ("what fires together wires together"). Links decay without reuse.
* **Forgetting**: strength decays on a curve slowed by importance, emotional intensity
  and rehearsal. Faded memories are kept for inspection but no longer recalled.
* **Novelty**: how unlike anything already known a new piece of information is. It
  drives curiosity satisfaction and surprise.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np

from ego.embed import Embedder, from_blob, to_blob
from ego.store import Store
from ego.util import clamp, dumps, now

DURABLE_KINDS = {"semantic", "reflection", "gist", "self"}
BASE_HALF_LIFE_DAYS = 3.0


@dataclass
class _Meta:
    ts: float
    kind: str
    importance: float
    strength: float
    last_access: float | None
    valence: float
    access_count: int


class Memory:
    def __init__(self, store: Store, embedder: Embedder):
        self.store = store
        self.embedder = embedder
        self.ids: list[int] = []
        self.vecs: list[np.ndarray] = []
        self.meta: dict[int, _Meta] = {}
        self._matrix: np.ndarray | None = None
        self._pos: dict[int, int] = {}
        self.activation: dict[int, float] = {}
        self.recently_surfaced: dict[int, float] = {}
        self.last_episode_id: int | None = None

    # --- loading -------------------------------------------------------------------------
    async def load(self) -> None:
        stored_embedder = self.store.get_meta("embedder")
        rows = self.store.query(
            "SELECT id, ts, kind, content, importance, strength, last_access, valence, access_count, embedding FROM memories WHERE faded=0 ORDER BY id"
        )
        needs_reembed = stored_embedder is not None and stored_embedder != self.embedder.name
        if needs_reembed and rows:
            texts = [r["content"] for r in rows]
            vecs: list[np.ndarray] = []
            for i in range(0, len(texts), 64):
                vecs.extend(await self.embedder.embed(texts[i : i + 64]))
            for r, v in zip(rows, vecs):
                self.store.execute("UPDATE memories SET embedding=? WHERE id=?", (to_blob(v), r["id"]))
                r["embedding"] = to_blob(v)
        self.store.set_meta("embedder", self.embedder.name)
        for r in rows:
            v = from_blob(r["embedding"])
            if v is None:
                v = await self.embedder.embed_one(r["content"])
                self.store.execute("UPDATE memories SET embedding=? WHERE id=?", (to_blob(v), r["id"]))
            self._index(r["id"], v, _Meta(r["ts"], r["kind"], r["importance"], r["strength"], r["last_access"], r["valence"], r["access_count"]))
        last = self.store.one("SELECT id FROM memories WHERE kind='episodic' ORDER BY id DESC LIMIT 1")
        self.last_episode_id = last["id"] if last else None

    def _index(self, mid: int, vec: np.ndarray, meta: _Meta) -> None:
        self._pos[mid] = len(self.ids)
        self.ids.append(mid)
        self.vecs.append(np.asarray(vec, dtype=np.float32))
        self.meta[mid] = meta
        self._matrix = None

    def _unindex(self, mid: int) -> None:
        if mid not in self._pos:
            return
        i = self._pos.pop(mid)
        self.ids.pop(i)
        self.vecs.pop(i)
        self.meta.pop(mid, None)
        self._pos = {m: j for j, m in enumerate(self.ids)}
        self._matrix = None
        self.activation.pop(mid, None)

    def _mat(self) -> np.ndarray | None:
        if not self.ids:
            return None
        if self._matrix is None:
            dims = {v.shape[0] for v in self.vecs}
            if len(dims) != 1:  # mixed dimensions after an embedder change; keep the majority
                dim = max(dims, key=lambda d: sum(1 for v in self.vecs if v.shape[0] == d))
                self.vecs = [v if v.shape[0] == dim else np.zeros(dim, dtype=np.float32) for v in self.vecs]
            self._matrix = np.vstack(self.vecs)
        return self._matrix

    def __len__(self) -> int:
        return len(self.ids)

    # --- writing -------------------------------------------------------------------------
    async def add(
        self,
        kind: str,
        content: str,
        importance: float = 0.3,
        valence: float = 0.0,
        arousal: float = 0.0,
        source: str = "",
        event_id: int | None = None,
        tags: list[str] | None = None,
        link_to: list[int] | None = None,
        vector: np.ndarray | None = None,
    ) -> int:
        content = (content or "").strip()
        if not content:
            raise ValueError("empty memory")
        vec = vector if vector is not None else await self.embedder.embed_one(content)
        ts = now()
        importance = clamp(importance)
        cur = self.store.execute(
            "INSERT INTO memories(ts, kind, content, importance, valence, arousal, strength, access_count, last_access, embedding, tags, source, event_id) "
            "VALUES(?,?,?,?,?,?,1,0,?,?,?,?,?)",
            (ts, kind, content, importance, clamp(valence, -1, 1), clamp(arousal), ts, to_blob(vec), dumps(tags or []), source, event_id),
        )
        mid = int(cur.lastrowid)
        self._index(mid, vec, _Meta(ts, kind, importance, 1.0, ts, valence, 0))
        if kind == "episodic":
            if self.last_episode_id:
                self.link(self.last_episode_id, mid, 0.25, "sequence")
            self.last_episode_id = mid
        for other in link_to or []:
            if other and other != mid:
                self.link(other, mid, 0.5, "derived")
        self.activation[mid] = max(self.activation.get(mid, 0.0), 0.6)
        return mid

    def link(self, a: int, b: int, delta: float, kind: str = "assoc") -> None:
        if a == b:
            return
        a, b = (a, b) if a < b else (b, a)
        row = self.store.one("SELECT weight, kind FROM links WHERE a=? AND b=?", (a, b))
        if row:
            w = clamp(row["weight"] + delta * (1 - row["weight"]))
            k = row["kind"] if row["kind"] != "assoc" else kind
            self.store.execute("UPDATE links SET weight=?, kind=?, updated=? WHERE a=? AND b=?", (w, k, now(), a, b))
        else:
            self.store.execute("INSERT INTO links(a, b, weight, kind, updated) VALUES(?,?,?,?,?)", (a, b, clamp(delta), kind, now()))

    def hebbian(self, ids: list[int], rate: float = 0.12) -> None:
        ids = [i for i in dict.fromkeys(ids) if i]
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                self.link(ids[i], ids[j], rate, "assoc")

    def neighbors(self, mid: int, limit: int = 8) -> list[dict]:
        return self.store.query(
            "SELECT CASE WHEN a=? THEN b ELSE a END AS id, weight, kind FROM links WHERE a=? OR b=? ORDER BY weight DESC LIMIT ?",
            (mid, mid, mid, limit),
        )

    # --- reading -------------------------------------------------------------------------
    def similarities(self, vec: np.ndarray) -> np.ndarray | None:
        m = self._mat()
        if m is None or m.shape[1] != vec.shape[0]:
            return None
        return m @ vec

    async def novelty(self, text: str | None = None, vec: np.ndarray | None = None) -> float:
        if vec is None:
            vec = await self.embedder.embed_one(text or "")
        sims = self.similarities(vec)
        if sims is None or sims.size == 0:
            return 1.0
        return clamp(1.0 - float(np.max(sims)))

    def _score(self, mid: int, sim: float, t: float) -> float:
        m = self.meta[mid]
        hours = (t - (m.last_access or m.ts)) / 3600.0
        recency = 0.5 ** (hours / 24.0)
        act = min(1.0, self.activation.get(mid, 0.0))
        return 1.0 * max(0.0, sim) + 0.22 * recency + 0.32 * m.importance + 0.12 * m.strength + 0.3 * act

    async def retrieve(
        self,
        query: str,
        k: int = 6,
        kinds: set[str] | None = None,
        exclude: set[int] | None = None,
        touch: bool = True,
        vec: np.ndarray | None = None,
    ) -> list[dict]:
        if not self.ids:
            return []
        if vec is None:
            vec = await self.embedder.embed_one(query)
        sims = self.similarities(vec)
        if sims is None:
            return []
        t = now()
        exclude = exclude or set()
        scored = []
        for idx, mid in enumerate(self.ids):
            if mid in exclude:
                continue
            m = self.meta[mid]
            if kinds and m.kind not in kinds:
                continue
            sim = float(sims[idx])
            if sim < 0.05 and self.activation.get(mid, 0.0) < 0.25:
                continue
            scored.append((self._score(mid, sim, t), sim, mid))
        scored.sort(reverse=True)
        top = scored[:k]
        if not top:
            return []
        ids = [mid for _, _, mid in top]
        rows = {r["id"]: r for r in self.store.query(
            f"SELECT id, ts, kind, content, importance, valence, strength, access_count FROM memories WHERE id IN ({','.join('?' * len(ids))})", ids
        )}
        out = []
        for score, sim, mid in top:
            r = rows.get(mid)
            if not r:
                continue
            r["score"] = round(score, 3)
            r["similarity"] = round(sim, 3)
            out.append(r)
        if touch:
            for r in out:
                self.touch(r["id"])
            self.spread([r["id"] for r in out[:3]], 0.5)
        return out

    def touch(self, mid: int) -> None:
        m = self.meta.get(mid)
        if not m:
            return
        t = now()
        m.access_count += 1
        m.last_access = t
        m.strength = min(1.0, m.strength + 0.2)
        self.store.execute(
            "UPDATE memories SET access_count=access_count+1, last_access=?, strength=? WHERE id=?", (t, m.strength, mid)
        )

    def get(self, mid: int) -> dict | None:
        r = self.store.one("SELECT id, ts, kind, content, importance, valence, arousal, strength, access_count, last_access, tags, source, event_id, faded, consolidated FROM memories WHERE id=?", (mid,))
        if not r:
            return None
        r["links"] = []
        for n in self.neighbors(mid, 12):
            other = self.store.one("SELECT id, kind, content FROM memories WHERE id=?", (n["id"],))
            if other:
                other.update(weight=round(n["weight"], 3), link_kind=n["kind"])
                r["links"].append(other)
        r["activation"] = round(self.activation.get(mid, 0.0), 3)
        return r

    # --- activation dynamics ------------------------------------------------------------------
    def spread(self, ids: list[int], amount: float) -> None:
        for mid in ids:
            if mid not in self.meta:
                continue
            self.activation[mid] = min(1.5, self.activation.get(mid, 0.0) + amount)
            for n in self.neighbors(mid, 6):
                nid = n["id"]
                if nid in self.meta:
                    self.activation[nid] = min(1.5, self.activation.get(nid, 0.0) + amount * 0.6 * n["weight"])

    async def prime(self, text: str, amount: float = 0.35, k: int = 4) -> None:
        """Let the current focus of attention activate semantically related memories."""
        if not self.ids or not text:
            return
        vec = await self.embedder.embed_one(text)
        sims = self.similarities(vec)
        if sims is None:
            return
        order = np.argsort(-sims)[:k]
        for idx in order:
            s = float(sims[idx])
            if s > 0.15:
                mid = self.ids[int(idx)]
                self.activation[mid] = min(1.5, self.activation.get(mid, 0.0) + amount * s)

    def tick(self, dt: float) -> None:
        k = 0.5 ** (dt / 45.0)
        dead = []
        for mid, a in self.activation.items():
            a *= k
            if a < 0.02:
                dead.append(mid)
            else:
                self.activation[mid] = a
        for mid in dead:
            del self.activation[mid]
        t = now()
        for mid, ts in list(self.recently_surfaced.items()):
            if t - ts > 1800:
                del self.recently_surfaced[mid]

    def newer_than(self, ts: float) -> set[int]:
        """Ids of memories formed since ts: still in working memory, so not 'recalled'."""
        return {mid for mid, m in self.meta.items() if m.ts >= ts}

    def most_active(self, exclude: set[int]) -> tuple[int, float] | None:
        best = None
        for mid, a in self.activation.items():
            if mid in exclude or mid in self.recently_surfaced:
                continue
            if best is None or a > best[1]:
                best = (mid, a)
        return best

    def wander(self, rng: random.Random) -> int | None:
        """Pick a memory for mind-wandering, weighted toward the important and emotional."""
        if not self.ids:
            return None
        sample = rng.sample(self.ids, min(40, len(self.ids)))
        weights = []
        for mid in sample:
            m = self.meta[mid]
            w = (0.2 + m.importance) * (0.3 + abs(m.valence)) * (0.3 + m.strength)
            if mid in self.recently_surfaced:
                w *= 0.05
            weights.append(w)
        return rng.choices(sample, weights=weights, k=1)[0]

    def content(self, mid: int) -> dict | None:
        return self.store.one("SELECT id, ts, kind, content, importance, valence FROM memories WHERE id=?", (mid,))

    # --- forgetting -----------------------------------------------------------------------------
    def decay(self, dt: float) -> int:
        """Weaken memories over ``dt`` seconds; returns how many faded."""
        faded = 0
        days = dt / 86400.0
        if days <= 0:
            return 0
        for mid in list(self.ids):
            m = self.meta[mid]
            hl = BASE_HALF_LIFE_DAYS * (1 + 4 * m.importance) * (1 + 0.5 * math.log1p(m.access_count)) * (1 + abs(m.valence))
            if m.kind in DURABLE_KINDS:
                hl *= 5
            m.strength *= 0.5 ** (days / hl)
            if m.strength < 0.06 and m.kind in ("episodic", "dream") and m.importance < 0.5:
                self.store.execute("UPDATE memories SET faded=1, strength=? WHERE id=?", (m.strength, mid))
                self._unindex(mid)
                faded += 1
            else:
                self.store.execute("UPDATE memories SET strength=? WHERE id=?", (m.strength, mid))
        self.store.execute("UPDATE links SET weight = weight * ? WHERE updated < ?", (0.5 ** (days / 14.0), now() - 3600))
        self.store.execute("DELETE FROM links WHERE weight < 0.03")
        return faded

    # --- queries for UI / consolidation -------------------------------------------------------------
    def unconsolidated(self, limit: int = 16) -> list[dict]:
        return self.store.query(
            "SELECT id, ts, kind, content, importance, valence FROM memories WHERE kind='episodic' AND consolidated=0 AND faded=0 ORDER BY id LIMIT ?",
            (limit,),
        )

    def mark_consolidated(self, ids: list[int]) -> None:
        if ids:
            self.store.execute(f"UPDATE memories SET consolidated=1 WHERE id IN ({','.join('?' * len(ids))})", ids)

    def vector_of(self, mid: int) -> np.ndarray | None:
        i = self._pos.get(mid)
        return self.vecs[i] if i is not None else None

    async def search(self, q: str = "", kind: str = "", limit: int = 60, include_faded: bool = False) -> list[dict]:
        if q:
            hits = await self.retrieve(q, k=limit, kinds={kind} if kind else None, touch=False)
            if hits:
                return hits
            like = f"%{q}%"
            return self.store.query(
                "SELECT id, ts, kind, content, importance, valence, strength, access_count, faded FROM memories WHERE content LIKE ? ORDER BY id DESC LIMIT ?",
                (like, limit),
            )
        sql = "SELECT id, ts, kind, content, importance, valence, strength, access_count, faded FROM memories"
        cond, params = [], []
        if kind:
            cond.append("kind=?")
            params.append(kind)
        if not include_faded:
            cond.append("faded=0")
        if cond:
            sql += " WHERE " + " AND ".join(cond)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        return self.store.query(sql, params)

    def graph(self, limit: int = 220) -> dict[str, Any]:
        nodes = self.store.query(
            "SELECT id, kind, content, importance, strength, valence FROM memories WHERE faded=0 ORDER BY (importance + strength*0.5) DESC, id DESC LIMIT ?",
            (limit,),
        )
        ids = {n["id"] for n in nodes}
        for n in nodes:
            n["content"] = n["content"][:160]
            n["activation"] = round(self.activation.get(n["id"], 0.0), 3)
        if not ids:
            return {"nodes": [], "links": []}
        q = ",".join("?" * len(ids))
        links = self.store.query(
            f"SELECT a, b, weight, kind FROM links WHERE a IN ({q}) AND b IN ({q}) AND weight >= 0.08", list(ids) + list(ids)
        )
        return {"nodes": nodes, "links": links}

    def stats(self) -> dict:
        rows = self.store.query("SELECT kind, COUNT(*) AS n FROM memories WHERE faded=0 GROUP BY kind")
        faded = self.store.scalar("SELECT COUNT(*) FROM memories WHERE faded=1") or 0
        links = self.store.scalar("SELECT COUNT(*) FROM links") or 0
        return {"by_kind": {r["kind"]: r["n"] for r in rows}, "total": len(self.ids), "faded": faded, "links": links, "active": len(self.activation)}
