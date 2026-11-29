"""Paired significance tests: same test items across conditions."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import binomtest


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact McNemar test on discordant pairs."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01 = int((a & ~b).sum())  # A right, B wrong
    n10 = int((~a & b).sum())  # A wrong, B right
    n = n01 + n10
    p = 1.0 if n == 0 else float(binomtest(n01, n, 0.5).pvalue)
    return {"a_only": n01, "b_only": n10, "p_value": p}


def paired_bootstrap(gold: list[str], pred_a: list[str], pred_b: list[str],
                     metric: Callable[[list[str], list[str]], float], n_boot: int = 1000, seed: int = 0) -> dict:
    """Bootstrap CI of metric(A) - metric(B) over resampled test items."""
    rng = np.random.default_rng(seed)
    g, a, b = np.array(gold), np.array(pred_a), np.array(pred_b)
    base = metric(list(g), list(a)) - metric(list(g), list(b))
    diffs = np.empty(n_boot)
    n = len(g)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = metric(list(g[idx]), list(a[idx])) - metric(list(g[idx]), list(b[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"diff": float(base), "ci_low": float(lo), "ci_high": float(hi), "p_value": min(p, 1.0)}


def bootstrap_ci(gold: list[str], pred: list[str], metric: Callable[[list[str], list[str]], float],
                 n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    g, p = np.array(gold), np.array(pred)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(g), len(g))
        vals.append(metric(list(g[idx]), list(p[idx])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
