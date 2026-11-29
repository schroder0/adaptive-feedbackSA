"""Confidence signals (A1): max-probability, margin, normalised entropy; temperature scaling;
verbalised-confidence parsing (ablation only)."""
from __future__ import annotations

import json
import math
import re

import numpy as np
from scipy.optimize import minimize_scalar


def features(probs: dict[str, float]) -> dict[str, float]:
    p = np.array(sorted(probs.values(), reverse=True), dtype=float)
    p = p / p.sum()
    ent = -float(np.sum(p * np.log(np.clip(p, 1e-12, 1))))
    return {
        "conf": float(p[0]),
        "margin": float(p[0] - (p[1] if len(p) > 1 else 0.0)),
        "entropy": ent / math.log(len(p)) if len(p) > 1 else 0.0,
    }


def probs_matrix(rows: list[dict], labels: list[str], key: str = "probs") -> np.ndarray:
    m = np.array([[r[key].get(lab, 0.0) for lab in labels] for r in rows], dtype=float)
    return m / m.sum(axis=1, keepdims=True)


class TemperatureScaler:
    """Single temperature T on log-probabilities, fit by NLL on validation. T > 1 softens
    (fixes over-confidence). Argmax never changes, so accuracy is unaffected."""

    def __init__(self, T: float = 1.0):
        self.T = T

    def fit(self, P: np.ndarray, y: np.ndarray) -> TemperatureScaler:
        logp = np.log(np.clip(P, 1e-12, 1))

        def nll(T: float) -> float:
            z = logp / T
            z = z - z.max(axis=1, keepdims=True)
            lse = np.log(np.exp(z).sum(axis=1))
            return float(-(z[np.arange(len(y)), y] - lse).mean())

        self.T = float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)
        return self

    def transform(self, P: np.ndarray) -> np.ndarray:
        z = np.log(np.clip(P, 1e-12, 1)) / self.T
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def transform_dict(self, probs: dict[str, float]) -> dict[str, float]:
        labels = list(probs)
        out = self.transform(np.array([[probs[lab] for lab in labels]]))[0]
        return dict(zip(labels, out.tolist()))


_JSON = re.compile(r"\{.*?\}", re.DOTALL)


def parse_verbalized(text: str, labels: list[str]) -> tuple[str | None, float | None]:
    """Parse {"label": ..., "confidence": ...}; tolerant of extra text and 0-100 scales."""
    m = _JSON.search(text)
    if not m:
        return None, None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None, None
    lab = str(obj.get("label", "")).strip().lower()
    label = next((x for x in labels if x.lower() == lab), None)
    try:
        c = float(obj.get("confidence"))
        c = c / 100 if c > 1 else c
        c = min(max(c, 0.0), 1.0)
    except (TypeError, ValueError):
        c = None
    return label, c
