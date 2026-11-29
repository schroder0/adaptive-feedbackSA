"""Text embedders for SBERT / MMR / K-Means retrieval. TF-IDF is the offline fallback."""
from __future__ import annotations

import numpy as np


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        self._fitted = False

    def fit(self, texts: list[str]) -> TfidfEmbedder:
        self.vec.fit(texts)
        self._fitted = True
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        x = self.vec.transform(texts).toarray().astype(np.float32)
        n = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.maximum(n, 1e-12)


class SBERTEmbedder:
    name = "sbert"

    def __init__(self, model_name: str = "sentence-transformers/paraphrase-mpnet-base-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> SBERTEmbedder:
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)


def build_embedder(name: str, sbert_model: str | None = None):
    if name == "tfidf":
        return TfidfEmbedder()
    if name == "sbert":
        return SBERTEmbedder(sbert_model or "sentence-transformers/paraphrase-mpnet-base-v2")
    raise ValueError(f"unknown embedder {name!r}")
