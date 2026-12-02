"""Embeddings: turning text into vectors so memories can be found by meaning.

The default ``HashEmbedder`` needs no model and no network. It hashes words, word pairs
and character n-grams into a fixed-size vector — crude, but it captures lexical overlap
well enough for associative recall. For better semantic recall, point the being at a
local embedding model through Ollama (``nomic-embed-text``) or an OpenAI-compatible server.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re

import aiohttp
import numpy as np

from ego.config import Config

log = logging.getLogger("ego.embed")

_WORD = re.compile(r"[a-zA-Z0-9_']+|[^\x00-\x7F]")
_STOP = frozenset(
    "a an the and or but if of to in on at by for with from as is are was were be been being it its "
    "this that these those i me my you your we our they them their he she his her so do does did not no "
    "yes can could would should will just than then there here what which who whom how when where why "
    "about into over under again very also only too some any all".split()
)


class HashEmbedder:
    name = "hash-v1"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _features(self, text: str) -> list[tuple[str, float]]:
        words = [w.lower() for w in _WORD.findall(text or "")]
        content = [w for w in words if w not in _STOP]
        feats: list[tuple[str, float]] = []
        for w in content:
            feats.append(("w:" + w, 1.0))
            if len(w) > 4:
                padded = f"<{w}>"
                for i in range(len(padded) - 3):
                    feats.append(("c:" + padded[i : i + 4], 0.25))
        for a, b in zip(content, content[1:]):
            feats.append((f"b:{a}_{b}", 0.6))
        return feats

    def embed_one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for feat, weight in self._features(text):
            h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if h[4] & 1 else -1.0
            v[idx] += sign * weight
        n = float(np.linalg.norm(v))
        if n > 0:
            v /= n
        return v

    async def embed(self, texts: list[str]) -> list[np.ndarray]:
        return [self.embed_one(t) for t in texts]


class RemoteEmbedder:
    """Embeddings from Ollama (/api/embed) or an OpenAI-compatible server (/embeddings)."""

    def __init__(self, kind: str, model: str, base_url: str, api_key: str | None = None):
        self.kind = kind
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.name = f"{kind}:{model}"
        self._fallback = HashEmbedder()
        self._failed = False

    async def embed(self, texts: list[str]) -> list[np.ndarray]:
        if self._failed:
            raise RuntimeError("remote embedder unavailable")
        timeout = aiohttp.ClientTimeout(total=60)
        async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as s:
            if self.kind == "ollama":
                async with s.post(f"{self.base_url}/api/embed", json={"model": self.model, "input": texts}) as r:
                    r.raise_for_status()
                    data = await r.json()
                vecs = data["embeddings"]
            else:
                headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
                async with s.post(f"{self.base_url}/embeddings", json={"model": self.model, "input": texts}, headers=headers) as r:
                    r.raise_for_status()
                    data = await r.json()
                vecs = [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]
        out = []
        for v in vecs:
            a = np.asarray(v, dtype=np.float32)
            n = float(np.linalg.norm(a))
            out.append(a / n if n > 0 else a)
        return out


class Embedder:
    """Facade with graceful degradation to the hash embedder if a remote model fails."""

    def __init__(self, cfg: Config):
        e = cfg.embeddings
        self.hash = HashEmbedder()
        self.remote: RemoteEmbedder | None = None
        if e.backend in ("ollama", "openai") and e.model:
            base = e.base_url or ("http://127.0.0.1:11434" if e.backend == "ollama" else cfg.llm.resolved_base_url())
            key = os.environ.get(cfg.llm.api_key_env) if cfg.llm.api_key_env else None
            self.remote = RemoteEmbedder(e.backend, e.model, base, key)
        self.name = self.remote.name if self.remote else self.hash.name
        self._warned = False

    async def embed(self, texts: list[str]) -> list[np.ndarray]:
        if self.remote is not None:
            try:
                return await asyncio.wait_for(self.remote.embed(texts), timeout=90)
            except Exception as exc:  # degrade rather than stall the mind
                if not self._warned:
                    log.warning("embedding model unavailable (%s); falling back to hash embeddings", exc)
                    self._warned = True
                self.remote = None
                self.name = self.hash.name
        return await self.hash.embed(texts)

    async def embed_one(self, text: str) -> np.ndarray:
        return (await self.embed([text]))[0]


def to_blob(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float32).tobytes()


def from_blob(b: bytes | None) -> np.ndarray | None:
    if not b:
        return None
    return np.frombuffer(b, dtype=np.float32)
