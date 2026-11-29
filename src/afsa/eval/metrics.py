"""Classification, efficiency, calibration, flip and slice metrics."""
from __future__ import annotations

from collections import defaultdict
from itertools import pairwise

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score


def f1_setup(labels: list[str]) -> tuple[str, str | None]:
    """Paper: binary F1 for 2-class tasks (positive class), macro-F1 otherwise."""
    if len(labels) == 2:
        return "binary", ("positive" if "positive" in labels else labels[-1])
    return "macro", None


def classification(gold: list[str], pred: list[str], labels: list[str]) -> dict:
    avg, pos = f1_setup(labels)
    kw = {"average": avg, "labels": labels if avg == "macro" else None, "zero_division": 0}
    if avg == "binary":
        kw["pos_label"] = pos
    p, r, f, _ = precision_recall_fscore_support(gold, pred, **kw)
    return {"accuracy": accuracy_score(gold, pred), "precision": p, "recall": r, "f1": f, "f1_type": avg}


def f1(gold: list[str], pred: list[str], labels: list[str]) -> float:
    """Fast numpy F1 (same definition as `classification`), used in sweeps and bootstraps."""
    g, p = np.asarray(gold), np.asarray(pred)
    avg, pos = f1_setup(labels)
    targets = [pos] if avg == "binary" else labels
    scores = []
    for lab in targets:
        tp = float(np.sum((p == lab) & (g == lab)))
        fp = float(np.sum((p == lab) & (g != lab)))
        fn = float(np.sum((p != lab) & (g == lab)))
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores))


def efficiency(records: list[dict]) -> dict:
    n = len(records)
    costs = [r["cost_usd"] for r in records if r.get("cost_usd") is not None]
    return {
        "n": n,
        "mean_calls": float(np.mean([r["calls"] for r in records])),
        "trigger_rate": float(np.mean([r["triggered"] for r in records])),
        "mean_input_tokens": float(np.mean([r["input_tokens"] for r in records])),
        "mean_latency_s": float(np.mean([r["latency_s"] for r in records])),
        "cost_per_1k_usd": (float(np.sum(costs)) / n * 1000) if len(costs) == n else None,
        "revert_rate": float(np.mean([r["reverted"] for r in records])),
    }


def flips(records: list[dict]) -> dict:
    """Among triggered reviews: wrong->right (fix), right->wrong (break), wrong->wrong, right->right."""
    out = {"fix": 0, "break": 0, "stay_wrong": 0, "stay_right": 0}
    for r in records:
        if not r["triggered"]:
            continue
        a, b = r["stage1_pred"] == r["gold"], r["final_pred"] == r["gold"]
        out["fix" if (not a and b) else "break" if (a and not b) else "stay_right" if a else "stay_wrong"] += 1
    out["net"] = out["fix"] - out["break"]
    return out


def slices(records: list[dict], labels: list[str]) -> dict:
    """F1 on reviews containing each detected pattern vs. reviews with none."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        pats = r.get("patterns") or []
        for p in pats:
            groups[p].append(r)
        if not pats:
            groups["none"].append(r)
    return {p: {"n": len(rs), "f1": f1([r["gold"] for r in rs], [r["final_pred"] for r in rs], labels),
                "accuracy": float(np.mean([r["gold"] == r["final_pred"] for r in rs]))}
            for p, rs in sorted(groups.items())}


# ---------------- calibration (A1) ----------------
def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def brier(P: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(P.shape[1])[y]
    return float(((P - onehot) ** 2).sum(axis=1).mean())


def error_auroc(conf: np.ndarray, correct: np.ndarray) -> float | None:
    """How well LOW confidence identifies WRONG predictions (0.5 = chance)."""
    wrong = ~correct.astype(bool)
    if wrong.all() or (~wrong).all():
        return None
    return float(roc_auc_score(wrong, -conf))


def reliability_curve(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out.append({"bin": float((lo + hi) / 2), "conf": float(conf[m].mean()),
                        "acc": float(correct[m].mean()), "n": int(m.sum())})
    return out


def confusion(gold: list[str], pred: list[str], labels: list[str]) -> list[list[int]]:
    return confusion_matrix(gold, pred, labels=labels).tolist()
