"""Routing policies and the per-review decision record (conditions C0-C6 and ablations).

Given cached stage-1 outputs and the refinement bank, a condition is a pure function -> exact,
cheap, and identical inputs across conditions. Hard guarantee: at most 2 LLM calls per review.
"""
from __future__ import annotations

import random

import numpy as np

from ..confidence.core import TemperatureScaler, features
from ..llm.cost import estimate_cost
from ..utils import stable_hash

MAX_CALLS = 2


def triggers(policy: str, stage1: list[dict], conf: np.ndarray, *, tau: float | None = None,
             rate: float | None = None, p_wrong: np.ndarray | None = None, threshold: float | None = None,
             seed: int = 0) -> np.ndarray:
    n = len(stage1)
    if policy == "none":
        return np.zeros(n, bool)
    if policy == "always":
        return np.ones(n, bool)
    if policy == "confidence":
        assert tau is not None, "confidence policy needs tau"
        return conf < tau
    if policy == "oracle":
        return np.array([r["pred"] != r["gold"] for r in stage1])
    if policy == "random":
        assert rate is not None, "random policy needs a trigger rate"
        rng = random.Random(stable_hash(seed, "random-router"))
        idx = rng.sample(range(n), round(rate * n))
        t = np.zeros(n, bool)
        t[idx] = True
        return t
    if policy == "learned":
        assert p_wrong is not None and threshold is not None
        return p_wrong >= threshold
    raise ValueError(f"unknown policy {policy!r}")


def calibrated_conf(stage1: list[dict], labels: list[str], scaler: TemperatureScaler | None) -> np.ndarray:
    P = np.array([[r["probs"].get(lab, 0.0) for lab in labels] for r in stage1], float)
    P = P / P.sum(axis=1, keepdims=True)
    if scaler is not None:
        P = scaler.transform(P)
    return P.max(axis=1)


def decide(stage1: list[dict], bank: dict[str, dict] | None, trig: np.ndarray, conf: np.ndarray, *,
           revert: bool, condition: str, model_cfg: dict) -> list[dict]:
    """Build one evaluation record per review."""
    records = []
    for r, t, c in zip(stage1, trig, conf):
        rec = {
            "id": r["id"], "gold": r["gold"], "condition": condition, "stage1_kind": r["kind"],
            "stage1_pred": r["pred"], "stage1_probs": r["probs"], "conf": float(c),
            "conf_raw": features(r["probs"])["conf"], "triggered": bool(t),
            "routes": None, "patterns": None, "refined_pred": None, "refined_conf": None,
            "reverted": False, "final_pred": r["pred"], "calls": 1,
            "input_tokens": r["input_tokens"], "output_tokens": r.get("output_tokens", 1),
            "latency_s": r["latency_s"],
        }
        if bank is not None:
            b = bank[r["id"]]
            rec["patterns"] = b["patterns"]
            if t:
                rconf = features(b["probs"])["conf"]
                rec.update(routes=b["routes"], refined_pred=b["pred"], refined_conf=rconf)
                rec["calls"] += 1
                rec["input_tokens"] += b["input_tokens"]
                rec["output_tokens"] += b.get("output_tokens", 1)
                rec["latency_s"] += b["latency_s"]
                if revert and b["pred"] != r["pred"] and rconf < rec["conf_raw"]:
                    rec["reverted"] = True  # A5: keep the initial label when refinement is less sure
                else:
                    rec["final_pred"] = b["pred"]
        assert rec["calls"] <= MAX_CALLS
        rec["cost_usd"] = estimate_cost(rec["input_tokens"], rec["output_tokens"], model_cfg)
        records.append(rec)
    return records
