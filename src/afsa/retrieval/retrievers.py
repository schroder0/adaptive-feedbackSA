"""The paper's five training-free demo retrievers.

All retrievers are fit on the candidate pool once and then rank any *subset* of it (needed because
Feedback-ICL retrieves k/2 from the wrong sub-pool Pw and k/2 from the correct sub-pool Pc).
`rank` returns pool indices in descending relevance.

Note on MMR: the paper uses BERTScore similarities (Ye et al., 2023); here MMR runs on the same
sentence embeddings as SBERT for speed. Document this if you report MMR.
"""
from __future__ import annotations

import random
import re

import numpy as np

from ..utils import stable_hash

_TOK = re.compile(r"\w+")


def _tokens(text: str) -> list[str]:
    return _TOK.findall(text.lower())


class Retriever:
    name = "base"

    def fit(self, texts: list[str]) -> Retriever:
        self.texts = texts
        return self

    def rank(self, query: str, candidates: list[int], k: int, seed: int = 0) -> list[int]:
        raise NotImplementedError


class RandomRetriever(Retriever):
    name = "random"

    def rank(self, query, candidates, k, seed=0):
        rng = random.Random(stable_hash(query, seed, "random"))
        cand = list(candidates)
        rng.shuffle(cand)
        return cand[:k]


class BM25Retriever(Retriever):
    name = "bm25"

    def fit(self, texts):
        from rank_bm25 import BM25Okapi

        super().fit(texts)
        self.bm25 = BM25Okapi([_tokens(t) or ["_"] for t in texts])
        return self

    def rank(self, query, candidates, k, seed=0):
        scores = self.bm25.get_scores(_tokens(query))
        return sorted(candidates, key=lambda i: (-scores[i], i))[:k]


class DenseRetriever(Retriever):
    """SBERT: cosine similarity in embedding space."""

    name = "sbert"

    def __init__(self, embedder):
        self.embedder = embedder

    def fit(self, texts):
        super().fit(texts)
        self.embedder.fit(texts)
        self.emb = self.embedder.encode(texts)
        return self

    def _q(self, query: str) -> np.ndarray:
        return self.embedder.encode([query])[0]

    def rank(self, query, candidates, k, seed=0):
        sims = self.emb @ self._q(query)
        return sorted(candidates, key=lambda i: (-sims[i], i))[:k]


class MMRRetriever(DenseRetriever):
    """Maximal marginal relevance: relevant but mutually complementary examples."""

    name = "mmr"

    def __init__(self, embedder, lam: float = 0.5):
        super().__init__(embedder)
        self.lam = lam

    def rank(self, query, candidates, k, seed=0):
        q = self._q(query)
        rel = {i: float(self.emb[i] @ q) for i in candidates}
        chosen: list[int] = []
        pool = set(candidates)
        while pool and len(chosen) < k:
            def mmr(i: int) -> float:
                red = max((float(self.emb[i] @ self.emb[j]) for j in chosen), default=0.0)
                return self.lam * rel[i] - (1 - self.lam) * red

            best = max(sorted(pool), key=mmr)
            chosen.append(best)
            pool.remove(best)
        # report in descending relevance (paper orders each sub-pool block by relevance)
        return sorted(chosen, key=lambda i: -rel[i])


class KMeansRetriever(DenseRetriever):
    """Paper: k-means the pool into 4 clusters, then sample examples from different clusters."""

    name = "kmeans"

    def __init__(self, embedder, n_clusters: int = 4, seed: int = 0):
        super().__init__(embedder)
        self.n_clusters = n_clusters
        self.seed = seed

    def fit(self, texts):
        from sklearn.cluster import KMeans

        super().fit(texts)
        n = min(self.n_clusters, len(texts))
        self.assign = KMeans(n_clusters=n, n_init=10, random_state=self.seed).fit_predict(self.emb)
        return self

    def rank(self, query, candidates, k, seed=0):
        rng = random.Random(stable_hash(query, seed, "kmeans"))
        groups: dict[int, list[int]] = {}
        for i in candidates:
            groups.setdefault(int(self.assign[i]), []).append(i)
        for g in groups.values():
            rng.shuffle(g)
        order = sorted(groups)
        rng.shuffle(order)
        out: list[int] = []
        while len(out) < k and any(groups.values()):
            for c in order:
                if groups[c] and len(out) < k:
                    out.append(groups[c].pop())
        return out


def build_retriever(name: str, embedder=None, seed: int = 0) -> Retriever:
    if name == "random":
        return RandomRetriever()
    if name == "bm25":
        return BM25Retriever()
    if embedder is None:
        raise ValueError(f"retriever {name!r} needs an embedder")
    if name == "sbert":
        return DenseRetriever(embedder)
    if name == "mmr":
        return MMRRetriever(embedder)
    if name == "kmeans":
        return KMeansRetriever(embedder, seed=seed)
    raise ValueError(f"unknown retriever {name!r}")
