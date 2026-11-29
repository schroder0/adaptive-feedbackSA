"""A4: data-driven pattern priorities, and A6: learned router features + model."""
from __future__ import annotations

import math

import numpy as np

from ..confidence.core import features as conf_features
from .rules import PATTERNS, detect


def pattern_error_stats(rows: list[dict]) -> dict[str, dict]:
    """rows need 'text' and 'correct'. Returns per-pattern support, error rate and lift over base."""
    base_err = 1 - float(np.mean([r["correct"] for r in rows])) if rows else 0.0
    stats = {}
    detected = [detect(r["text"]).patterns for r in rows]
    for p in PATTERNS:
        sub = [r for r, ps in zip(rows, detected) if p in ps]
        err = 1 - float(np.mean([r["correct"] for r in sub])) if sub else 0.0
        stats[p] = {"support": len(sub), "error_rate": err, "lift": (err / base_err) if base_err > 0 else 0.0}
    stats["_base"] = {"support": len(rows), "error_rate": base_err, "lift": 1.0}
    return stats


def active_patterns(stats: dict[str, dict], min_lift: float = 1.1, min_support: int = 8) -> list[str]:
    return [p for p in PATTERNS if stats[p]["support"] >= min_support and stats[p]["lift"] >= min_lift]


class RouterFeaturizer:
    """Features for the learned router: confidence signals, length, pattern flags, similarity to Pw/Pc."""

    def __init__(self, pool_records: list[dict]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit([r["text"] for r in pool_records])
        pw = [r["text"] for r in pool_records if not r["correct"]]
        pc = [r["text"] for r in pool_records if r["correct"]]
        self.pw = self.vec.transform(pw) if pw else None
        self.pc = self.vec.transform(pc) if pc else None

    def names(self) -> list[str]:
        return ["conf", "margin", "entropy", "log_len"] + [f"pat_{p}" for p in PATTERNS] + ["sim_pw", "sim_pc"]

    def transform(self, rows: list[dict], probs_key: str = "probs") -> np.ndarray:
        X = []
        q = self.vec.transform([r["text"] for r in rows])
        sim_pw = (q @ self.pw.T).max(axis=1).toarray().ravel() if self.pw is not None else np.zeros(len(rows))
        sim_pc = (q @ self.pc.T).max(axis=1).toarray().ravel() if self.pc is not None else np.zeros(len(rows))
        for i, r in enumerate(rows):
            f = conf_features(r[probs_key])
            pats = set(detect(r["text"]).patterns)
            X.append([f["conf"], f["margin"], f["entropy"], math.log1p(len(r["text"].split()))]
                     + [float(p in pats) for p in PATTERNS] + [sim_pw[i], sim_pc[i]])
        return np.asarray(X, dtype=float)


class LearnedRouter:
    """Logistic regression predicting P(stage-1 prediction is wrong). Fit on validation only."""

    def __init__(self, featurizer: RouterFeaturizer, C: float = 1.0):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.feat = featurizer
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))

    def fit(self, rows: list[dict]) -> LearnedRouter:
        y = np.array([r["pred"] != r["gold"] for r in rows], dtype=int)
        self.model.fit(self.feat.transform(rows), y)
        return self

    def p_wrong(self, rows: list[dict]) -> np.ndarray:
        return self.model.predict_proba(self.feat.transform(rows))[:, 1]

    def cv_p_wrong(self, rows: list[dict], folds: int = 5, seed: int = 0) -> np.ndarray:
        """Out-of-fold predictions on validation, used to choose the threshold without overfitting."""
        from sklearn.base import clone
        from sklearn.model_selection import StratifiedKFold

        X = self.feat.transform(rows)
        y = np.array([r["pred"] != r["gold"] for r in rows], dtype=int)
        out = np.zeros(len(rows))
        if y.sum() < folds or (len(y) - y.sum()) < folds:
            return self.fit(rows).p_wrong(rows)
        for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
            m = clone(self.model).fit(X[tr], y[tr])
            out[te] = m.predict_proba(X[te])[:, 1]
        return out
