"""Aggregate metrics.json across datasets and seeds into summary tables (mean +- std over seeds)."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import read_json

COLS = [
    ("f1", lambda r: r["classification"]["f1"]),
    ("accuracy", lambda r: r["classification"]["accuracy"]),
    ("mean_calls", lambda r: r["efficiency"]["mean_calls"]),
    ("trigger_rate", lambda r: r["efficiency"]["trigger_rate"]),
    ("mean_input_tokens", lambda r: r["efficiency"]["mean_input_tokens"]),
    ("mean_latency_s", lambda r: r["efficiency"]["mean_latency_s"]),
    ("cost_per_1k_usd", lambda r: r["efficiency"]["cost_per_1k_usd"]),
    ("fix", lambda r: r["flips"]["fix"]),
    ("break", lambda r: r["flips"]["break"]),
]


def collect(exp_dir: str | Path) -> list[dict]:
    rows = []
    for mpath in sorted(Path(exp_dir).glob("*/seed*/metrics.json")):
        m = read_json(mpath)
        ds, seed = m["meta"]["dataset"], m["meta"]["seed"]
        for cond, r in m["conditions"].items():
            row = {"dataset": ds, "seed": seed, "condition": cond}
            for name, fn in COLS:
                row[name] = fn(r)
            s = m["significance"].get(cond)
            if s:
                row["dF1_vs_ref"] = -s["f1_diff_bootstrap"]["diff"]  # this condition minus reference
                row["sig_p_bootstrap"] = s["f1_diff_bootstrap"]["p_value"]
                row["sig_p_mcnemar"] = s["mcnemar"]["p_value"]
            rows.append(row)
    return rows


def summarize(exp_dir: str | Path) -> tuple[pd.DataFrame, str]:
    rows = collect(exp_dir)
    if not rows:
        raise FileNotFoundError(f"no metrics.json under {exp_dir}")
    df = pd.DataFrame(rows)
    order = {c: i for i, c in enumerate(["C0", "C1", "C2", "C3", "C4", "C5", "C6"])}
    md = []
    for ds, g in df.groupby("dataset"):
        md.append(f"### {ds}  (mean ± std over {g['seed'].nunique()} seed(s))\n")
        md.append("| Condition | F1 | Acc | Calls/review | Trigger | Tokens/review | Latency s | $ per 1k | Fix/Break | Sig. vs ref (p<0.05 seeds) |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        conds = sorted(g["condition"].unique(), key=lambda c: (order.get(c, 99), c))
        for c in conds:
            h = g[g["condition"] == c]

            def ms(col: str, pct: bool = False, digits: int = 2, h=h) -> str:
                v = h[col].dropna().astype(float)
                if v.empty:
                    return "–"
                k = 100 if pct else 1
                return f"{v.mean() * k:.{digits}f} ± {v.std(ddof=0) * k:.{digits}f}" if len(v) > 1 else f"{v.mean() * k:.{digits}f}"

            sig = "ref"
            if "sig_p_bootstrap" in h and h["sig_p_bootstrap"].notna().any():
                n_sig = int((h["sig_p_bootstrap"] < 0.05).sum())
                sig = f"ΔF1 {h['dF1_vs_ref'].mean() * 100:+.2f} ({n_sig}/{len(h)})"
            md.append(
                f"| {c} | {ms('f1', True)} | {ms('accuracy', True)} | {ms('mean_calls')} | {ms('trigger_rate', True, 1)}% "
                f"| {ms('mean_input_tokens', digits=0)} | {ms('mean_latency_s', digits=3)} | {ms('cost_per_1k_usd', digits=3)} "
                f"| {int(h['fix'].mean())}/{int(h['break'].mean())} | {sig} |"
            )
        md.append("")
    return df, "\n".join(md)


def per_dataset_means(df: pd.DataFrame) -> dict:
    out: dict = defaultdict(dict)
    for (ds, c), g in df.groupby(["dataset", "condition"]):
        out[ds][c] = {k: float(np.mean(g[k])) for k in ("f1", "mean_calls")}
    return out
