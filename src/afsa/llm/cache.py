"""Persistent SQLite cache: identical (model, settings, prompt, labels) never hits the model twice.

Cache hits keep the ORIGINAL latency and token counts so efficiency metrics stay honest,
and are marked `cached=True`.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from ..types import ScoreResult
from ..utils import sha256_text
from .base import LLM, GenResult


class CachedLLM(LLM):
    def __init__(self, inner: LLM, path: str | Path):
        self.inner = inner
        self.model_id = inner.model_id
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")
        self._lock = threading.Lock()
        self._sig = json.dumps(inner.signature(), sort_keys=True)
        self.hits = 0
        self.misses = 0

    def signature(self) -> dict:
        return self.inner.signature()

    def _key(self, kind: str, prompt: str, extra: object) -> str:
        return sha256_text(json.dumps([kind, self._sig, prompt, extra], ensure_ascii=False))

    def _get(self, key: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def _put_many(self, items: list[tuple[str, dict]]) -> None:
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)",
                [(k, json.dumps(v, ensure_ascii=False)) for k, v in items],
            )
            self._conn.commit()

    def score(self, prompt: str, labels: list[str]) -> ScoreResult:
        return self.score_batch([prompt], labels)[0]

    def score_batch(self, prompts: list[str], labels: list[str]) -> list[ScoreResult]:
        keys = [self._key("score", p, labels) for p in prompts]
        out: list[ScoreResult | None] = []
        miss_idx = []
        for i, k in enumerate(keys):
            hit = self._get(k)
            if hit is None:
                out.append(None)
                miss_idx.append(i)
            else:
                r = ScoreResult.from_dict(hit)
                r.cached = True
                out.append(r)
        self.hits += len(prompts) - len(miss_idx)
        self.misses += len(miss_idx)
        if miss_idx:
            fresh = self.inner.score_batch([prompts[i] for i in miss_idx], labels)
            self._put_many([(keys[i], r.to_dict()) for i, r in zip(miss_idx, fresh)])
            for i, r in zip(miss_idx, fresh):
                out[i] = r
        return out  # type: ignore[return-value]

    def generate(self, prompt: str, max_new_tokens: int = 128) -> GenResult:
        key = self._key("gen", prompt, max_new_tokens)
        hit = self._get(key)
        if hit is not None:
            hit["cached"] = True
            return GenResult(**hit)
        r = self.inner.generate(prompt, max_new_tokens)
        self._put_many([(key, r.__dict__)])
        return r
