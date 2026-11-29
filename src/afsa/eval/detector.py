"""Phase 5: score the pattern detector against hand tags (A8).

1. `afsa detector-sample` exports N validation reviews to a CSV with one empty 0/1 column per pattern.
2. You (or two annotators) fill the columns by hand.
3. `afsa detector-eval --tags file.csv` reports precision / recall / F1 per pattern.
"""
from __future__ import annotations

import random

import pandas as pd

from ..patterns.rules import PATTERNS, detect


def export_sample(rows: list[dict], n: int, out_csv: str, seed: int = 0) -> None:
    rng = random.Random(seed)
    sample = rng.sample(rows, min(n, len(rows)))
    df = pd.DataFrame([{"id": r["id"], "text": r["text"], **{p: "" for p in PATTERNS}} for r in sample])
    df.to_csv(out_csv, index=False)


def evaluate_tags(csv_path: str, use_spacy: bool = False) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    preds = [set(detect(t, use_spacy).patterns) for t in df["text"]]
    out = []
    for p in PATTERNS:
        if p not in df.columns or df[p].isna().all():
            continue
        gold = df[p].fillna(0).astype(int).astype(bool).tolist()
        pr = [p in s for s in preds]
        tp = sum(g and q for g, q in zip(gold, pr))
        fp = sum((not g) and q for g, q in zip(gold, pr))
        fn = sum(g and (not q) for g, q in zip(gold, pr))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out.append({"pattern": p, "support": sum(gold), "predicted": sum(pr), "precision": prec, "recall": rec, "f1": f})
    return pd.DataFrame(out)
