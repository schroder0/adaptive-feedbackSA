import json
import shutil
from pathlib import Path

import numpy as np

from afsa.cli import main
from afsa.config import load_experiment
from afsa.controller.policy import MAX_CALLS, decide, triggers
from afsa.eval import metrics as M
from afsa.eval.significance import mcnemar, paired_bootstrap

REPO = Path(__file__).resolve().parents[1]


def _rows(n=40):
    s1, bank = [], {}
    for i in range(n):
        gold = "positive" if i % 2 else "negative"
        pred = gold if i % 3 else ("negative" if gold == "positive" else "positive")
        conf = 0.5 + (i % 10) / 20
        s1.append({"id": str(i), "gold": gold, "pred": pred, "kind": "fbicl", "text": "x",
                   "probs": {pred: conf, ("negative" if pred == "positive" else "positive"): 1 - conf},
                   "input_tokens": 100, "latency_s": 0.1})
        other = "negative" if gold == "positive" else "positive"
        bank[str(i)] = {"pred": gold, "probs": {gold: 0.9, other: 0.1},
                        "routes": ["other"], "patterns": [], "input_tokens": 150, "latency_s": 0.2}
    return s1, bank


def test_policies_and_call_budget():
    s1, bank = _rows()
    conf = np.array([max(r["probs"].values()) for r in s1])
    assert not triggers("none", s1, conf).any() and triggers("always", s1, conf).all()
    oracle = triggers("oracle", s1, conf)
    assert oracle.tolist() == [r["pred"] != r["gold"] for r in s1]
    rnd = triggers("random", s1, conf, rate=0.25, seed=3)
    assert rnd.sum() == 10
    for pol, kw in [("always", {}), ("confidence", {"tau": 0.8}), ("oracle", {})]:
        recs = decide(s1, bank, triggers(pol, s1, conf, **kw), conf, revert=True, condition=pol, model_cfg={})
        assert max(r["calls"] for r in recs) <= MAX_CALLS
        assert all(r["calls"] == 1 + r["triggered"] for r in recs)
    recs = decide(s1, bank, oracle, conf, revert=False, condition="C6", model_cfg={})
    assert all(r["final_pred"] == r["gold"] for r in recs)


def test_revert_rule_keeps_more_confident_initial():
    s1 = [{"id": "a", "gold": "positive", "pred": "positive", "kind": "fbicl", "text": "x",
           "probs": {"positive": 0.95, "negative": 0.05}, "input_tokens": 1, "latency_s": 0}]
    bank = {"a": {"pred": "negative", "probs": {"negative": 0.6, "positive": 0.4}, "routes": ["other"],
                  "patterns": [], "input_tokens": 1, "latency_s": 0}}
    r = decide(s1, bank, np.array([True]), np.array([0.5]), revert=True, condition="t", model_cfg={})[0]
    assert r["reverted"] and r["final_pred"] == "positive"
    r = decide(s1, bank, np.array([True]), np.array([0.5]), revert=False, condition="t", model_cfg={})[0]
    assert not r["reverted"] and r["final_pred"] == "negative"


def test_significance_helpers():
    a = np.array([1, 1, 1, 0, 1, 1] * 20, bool)
    b = np.array([1, 0, 0, 0, 1, 0] * 20, bool)
    assert mcnemar(a, b)["p_value"] < 0.01
    g = ["positive", "negative"] * 50
    res = paired_bootstrap(g, g, ["positive"] * 100, lambda x, y: M.f1(x, y, ["negative", "positive"]), n_boot=200)
    assert res["diff"] > 0 and res["ci_low"] > 0


def test_end_to_end_smoke(tmp_path, monkeypatch):
    """Whole pipeline on the toy dataset with the mock LLM, through the CLI."""
    monkeypatch.chdir(tmp_path)
    shutil.copytree(REPO / "configs", tmp_path / "configs")
    cfg_path = tmp_path / "configs" / "exp_smoke.yaml"
    assert main(["all", "--exp", str(cfg_path), "--datasets", "toy", "--seeds", "0", "--log", "WARNING"]) == 0
    cfg = load_experiment(cfg_path)
    d = tmp_path / cfg["runs_dir"] / cfg["name"] / "toy" / "seed0"
    m = json.loads((d / "metrics.json").read_text())
    conds = m["conditions"]
    assert set(cfg["conditions"]) == set(conds)
    assert conds["C2"]["efficiency"]["mean_calls"] == 2.0 and conds["C1"]["efficiency"]["mean_calls"] == 1.0
    assert 1.0 <= conds["C4"]["efficiency"]["mean_calls"] < 2.0
    assert conds["C5"]["efficiency"]["trigger_rate"] == conds["C4"]["efficiency"]["trigger_rate"]
    assert conds["C6"]["classification"]["f1"] >= conds["C1"]["classification"]["f1"]
    for f in ("pareto.png", "reliability.png", "confusion_C1_C4.png"):
        assert (d / "figures" / f).exists()
    # resumable: a second run reuses every output and gives identical numbers
    assert main(["evaluate", "--exp", str(cfg_path), "--datasets", "toy", "--seeds", "0", "--log", "WARNING"]) == 0
    assert json.loads((d / "metrics.json").read_text()) == m
    assert main(["report", "--exp", str(cfg_path)]) == 0
    assert (tmp_path / "runs" / "smoke" / "report" / "summary.md").exists()
    # online controller (deployable C4) uses at most two calls
    from afsa.pipeline import Run

    trace = Run(cfg, "toy", 0).online_controller()("Oh great, the phone crashed again. Just what I needed!")
    assert trace.calls in (1, 2) and trace.final_pred in ("negative", "neutral", "positive")
