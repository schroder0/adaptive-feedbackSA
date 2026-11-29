"""End-to-end experiment pipeline for one (experiment, dataset, seed). Every step writes its output
under runs/<exp>/<dataset>/seed<k>/ and is skipped if the output exists (resumable); `force` redoes it.

Order:
  splits -> pool prior predictions -> stage 1 (icl, fbicl) on val+test -> pattern priorities (val)
  -> refinement banks (val+test) -> tune (temperature, tau, learned router; validation only)
  -> evaluate conditions on test (touches test labels only here) -> figures
"""
from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path

import numpy as np

from .confidence.core import TemperatureScaler, probs_matrix
from .config import dataset_spec, run_dir, splits_dir, task_spec
from .controller.policy import calibrated_conf, decide, triggers
from .controller.refine import RefinePromptBuilder, run_refine_bank
from .data.loaders import load_split
from .data.splits import load_splits, make_splits, save_splits
from .eval import metrics as M
from .eval import plots
from .eval.significance import bootstrap_ci, mcnemar, paired_bootstrap
from .feedback_icl.core import FeedbackICLBuilder, ICLBuilder, predict_pool, run_stage1
from .llm.factory import build_llm
from .patterns.analysis import LearnedRouter, RouterFeaturizer, active_patterns, pattern_error_stats
from .prompts.templates import PROMPT_VERSION
from .retrieval.embedders import build_embedder
from .retrieval.retrievers import build_retriever
from .utils import read_json, read_jsonl, set_seed, write_json, write_jsonl

log = logging.getLogger(__name__)
_LLMS: dict[str, object] = {}

STAGE1_KINDS = ("icl", "fbicl")
SPLITS = ("val", "test")


def get_llm(model_cfg: dict):
    key = json.dumps(model_cfg, sort_keys=True)
    if key not in _LLMS:
        _LLMS[key] = build_llm(model_cfg)
    return _LLMS[key]


class Run:
    def __init__(self, cfg: dict, dataset: str, seed: int, force: bool = False):
        self.cfg, self.dataset, self.seed, self.force = cfg, dataset, seed, force
        self.spec = task_spec(dataset)
        self.labels = self.spec.labels
        self.dir = run_dir(cfg, dataset, seed)
        self.sdir = splits_dir(cfg, dataset, seed)
        self.bs = int(cfg["model"].get("batch_size", 8))
        self._splits = None
        self._retriever = None
        self._done: set[Path] = set()  # outputs written in this process (force recomputes once)
        set_seed(seed)

    # ---------------- helpers ----------------
    @property
    def llm(self):
        return get_llm(self.cfg["model"])

    def _cached(self, path: Path) -> bool:
        return path.exists() and (not self.force or path in self._done)

    def _meta(self) -> dict:
        return {"exp": self.cfg["name"], "dataset": self.dataset, "seed": self.seed,
                "model": self.cfg["model"].get("model_name"), "prompt_version": PROMPT_VERSION}

    # ---------------- phase 1: splits ----------------
    def splits(self) -> dict:
        if self._splits is not None:
            return self._splits
        if (self.sdir / "manifest.json").exists() and (not self.force or getattr(self, "force_splits_done", False)):
            self._splits = load_splits(self.sdir)
            return self._splits
        ds = dataset_spec(self.dataset)
        d = self.cfg["data"]
        sp = make_splits(load_split(ds, "train"), load_split(ds, "test"), self.labels,
                         d["pool_size"], d["val_size"], d["test_size"], self.seed, d.get("test_seed", 1234))
        save_splits(sp, self.sdir, {"dataset": self.dataset, "seed": self.seed, **d})
        self.force_splits_done = True
        self._splits = sp
        return sp

    # ---------------- phase 3: retrieval + feedback-ICL ----------------
    def retriever(self):
        if self._retriever is None:
            icl = self.cfg["icl"]
            name = icl.get("retriever", "kmeans")
            emb = None if name in ("random", "bm25") else build_embedder(icl.get("embedder", "sbert"),
                                                                          icl.get("sbert_model"))
            self._retriever = build_retriever(name, emb, self.seed).fit([e.text for e in self.splits()["pool"]])
        return self._retriever

    def pool_records(self) -> list[dict]:
        p = self.dir / "pool_preds.jsonl"
        if self._cached(p):
            return read_jsonl(p)
        recs = predict_pool(self.splits()["pool"], self.spec, self.llm, self.cfg["icl"].get("pool_demo_k", 4),
                            self.seed, self.bs)
        write_jsonl(p, recs)
        self._done.add(p)
        return recs

    def builder(self, kind: str):
        icl = self.cfg["icl"]
        if kind == "icl":
            return ICLBuilder(self.spec, self.splits()["pool"], self.retriever(), icl["k"])
        return FeedbackICLBuilder(self.spec, self.pool_records(), self.retriever(), icl["k"],
                                  icl.get("wrong_ratio", 0.5), icl.get("feedback", "fc1fa1"))

    def stage1(self, kind: str, split: str) -> list[dict]:
        p = self.dir / f"stage1_{kind}_{split}.jsonl"
        if self._cached(p):
            return read_jsonl(p)
        rows = run_stage1(kind, self.splits()[split], self.builder(kind), self.llm, self.spec, self.seed, self.bs)
        write_jsonl(p, rows)
        self._done.add(p)
        return rows

    # ---------------- phase 5: patterns + refinement ----------------
    def pattern_priorities(self) -> dict:
        p = self.dir / "pattern_stats.json"
        if self._cached(p):
            return read_json(p)
        pp = self.cfg["refine"].get("pattern_priority", {})
        rows = [{"text": r["text"], "correct": r["pred"] == r["gold"]} for r in self.stage1("fbicl", "val")]
        stats = pattern_error_stats(rows)
        active = (active_patterns(stats, pp.get("min_lift", 1.1), pp.get("min_support", 8))
                  if pp.get("enabled", True) else None)
        out = {"stats": stats, "active": active, "computed_on": "val stage-1 (fbicl)"}
        write_json(p, out)
        self._done.add(p)
        return out

    def refine_builder(self) -> RefinePromptBuilder:
        rc = self.cfg["refine"]
        return RefinePromptBuilder(self.spec, self.pool_records(), self.retriever(),
                                   self.pattern_priorities()["active"], rc.get("max_routes", 2),
                                   self.cfg["icl"].get("feedback", "fc1fa1"))

    def needed_banks(self) -> set[tuple[str, str]]:
        return {(c["stage1"], c["variant"]) for c in self.cfg["conditions"].values()
                if c.get("policy", "none") != "none"}

    def bank(self, kind: str, variant: str, split: str) -> dict[str, dict]:
        p = self.dir / f"refine_{kind}_{variant}_{split}.jsonl"
        if self._cached(p):
            return {r["id"]: r for r in read_jsonl(p)}
        vcfg = self.cfg["refine"]["variants"][variant]
        rows = run_refine_bank(self.stage1(kind, split), self.refine_builder(), variant, vcfg, self.llm,
                               self.spec, self.seed, self.bs)
        write_jsonl(p, rows)
        self._done.add(p)
        return {r["id"]: r for r in rows}

    # ---------------- phase 7: tuning on validation ----------------
    def _scaler(self, kind: str, T: dict | None = None) -> TemperatureScaler | None:
        if not self.cfg["tune"].get("calibrate", True):
            return None
        return TemperatureScaler((T or self.tuned()["temperature"])[kind])

    def _choose(self, points: list[dict]) -> dict:
        budget = self.cfg["tune"].get("call_budget", 1.3)
        ok = [p for p in points if p["mean_calls"] <= budget + 1e-9] or [min(points, key=lambda p: p["mean_calls"])]
        best = max(p["f1"] for p in ok)
        return min((p for p in ok if p["f1"] >= best - 1e-9), key=lambda p: p["mean_calls"])

    def tuned(self) -> dict:
        p = self.dir / "tune.json"
        if self._cached(p):
            return read_json(p)
        tcfg = self.cfg["tune"]
        out: dict = {"temperature": {}, "calibration_val": {}, "conditions": {}, "call_budget": tcfg["call_budget"]}
        val = {k: self.stage1(k, "val") for k in STAGE1_KINDS}
        for kind, rows in val.items():
            P = probs_matrix(rows, self.labels)
            y = np.array([self.labels.index(r["gold"]) for r in rows])
            sc = TemperatureScaler().fit(P, y)
            out["temperature"][kind] = sc.T if tcfg.get("calibrate", True) else 1.0
            correct = P.argmax(1) == y
            Pc = sc.transform(P)
            out["calibration_val"][kind] = {
                "T": sc.T,
                "ece_raw": M.ece(P.max(1), correct), "ece_cal": M.ece(Pc.max(1), correct),
                "brier_raw": M.brier(P, y), "brier_cal": M.brier(Pc, y),
                "error_auroc_conf": M.error_auroc(P.max(1), correct),
                "error_auroc_margin": M.error_auroc(np.sort(P, 1)[:, -1] - np.sort(P, 1)[:, -2], correct),
                "reliability_raw": M.reliability_curve(P.max(1), correct),
                "reliability_cal": M.reliability_curve(Pc.max(1), correct),
            }
        g = tcfg["tau_grid"]
        grid = np.round(np.arange(g["start"], g["stop"] + 1e-9, g["step"]), 4)
        for name, c in self.cfg["conditions"].items():
            pol = c.get("policy", "none")
            if pol not in ("confidence", "learned"):
                continue
            s1 = val[c["stage1"]]
            bank = self.bank(c["stage1"], c["variant"], "val")
            conf = calibrated_conf(s1, self.labels, self._scaler(c["stage1"], out["temperature"]))
            gold = [r["gold"] for r in s1]
            if pol == "confidence":
                thresholds, scores, above = grid, conf, False
            else:
                router = LearnedRouter(RouterFeaturizer(self.pool_records()))
                scores = router.cv_p_wrong(s1, seed=self.seed)
                thresholds, above = np.unique(np.quantile(scores, np.linspace(0, 1, 101))), True
                router.fit(s1)
                with open(self.dir / f"router_{name}.pkl", "wb") as f:
                    pickle.dump(router, f)
            points = []
            for t in thresholds:
                trig = (scores >= t) if above else (scores < t)
                recs = decide(s1, bank, trig, conf, revert=c.get("revert", False), condition=name,
                              model_cfg=self.cfg["model"])
                points.append({"threshold": float(t), "f1": M.f1(gold, [r["final_pred"] for r in recs], self.labels),
                               "mean_calls": float(np.mean([r["calls"] for r in recs]))})
            best = self._choose(points)
            out["conditions"][name] = {"policy": pol, "threshold": best["threshold"], "val_f1": best["f1"],
                                       "val_mean_calls": best["mean_calls"], "sweep": points}
        write_json(p, out)
        self._done.add(p)
        return out

    # ---------------- phase 7/8: evaluation on test ----------------
    def evaluate(self) -> dict:
        p = self.dir / "metrics.json"
        if self._cached(p):
            return read_json(p)
        tune = self.tuned()
        test = {k: self.stage1(k, "test") for k in STAGE1_KINDS}
        conds = self.cfg["conditions"]
        order = sorted(conds, key=lambda n: 1 if conds[n].get("policy") == "random" else 0)
        results: dict[str, dict] = {}
        recs_by: dict[str, list[dict]] = {}
        for name in order:
            c = conds[name]
            pol = c.get("policy", "none")
            s1 = test[c["stage1"]]
            conf = calibrated_conf(s1, self.labels, self._scaler(c["stage1"], tune["temperature"]))
            bank = self.bank(c["stage1"], c["variant"], "test") if pol != "none" else None
            kw: dict = {"seed": self.seed}
            if pol == "confidence":
                kw["tau"] = tune["conditions"][name]["threshold"]
            elif pol == "random":
                kw["rate"] = results[c["match"]]["efficiency"]["trigger_rate"]
            elif pol == "learned":
                with open(self.dir / f"router_{name}.pkl", "rb") as f:
                    router = pickle.load(f)
                kw["p_wrong"] = router.p_wrong(s1)
                kw["threshold"] = tune["conditions"][name]["threshold"]
            trig = triggers(pol, s1, conf, **kw)
            recs = decide(s1, bank, trig, conf, revert=c.get("revert", False), condition=name,
                          model_cfg=self.cfg["model"])
            for r in recs:
                r.update(self._meta())
            write_jsonl(self.dir / "records" / f"{name}.jsonl", recs)
            recs_by[name] = recs
            gold, pred = [r["gold"] for r in recs], [r["final_pred"] for r in recs]
            f1fn = lambda g, q: M.f1(g, q, self.labels)
            results[name] = {
                "config": c, **{k: v for k, v in kw.items() if k in ("tau", "rate", "threshold")},
                "classification": M.classification(gold, pred, self.labels),
                "f1_ci95": bootstrap_ci(gold, pred, f1fn, n_boot=500, seed=self.seed),
                "efficiency": M.efficiency(recs),
                "flips": M.flips(recs),
                "slices": M.slices(recs, self.labels) if bank is not None else None,
                "confusion": M.confusion(gold, pred, self.labels),
            }

        ref = self.cfg.get("compare_to", "C4")
        sig = {}
        if ref in recs_by:
            a = recs_by[ref]
            gold = [r["gold"] for r in a]
            for name, b in recs_by.items():
                if name == ref:
                    continue
                ca = np.array([r["final_pred"] == r["gold"] for r in a])
                cb = np.array([r["final_pred"] == r["gold"] for r in b])
                sig[name] = {"mcnemar": mcnemar(ca, cb),
                             "f1_diff_bootstrap": paired_bootstrap(
                                 gold, [r["final_pred"] for r in a], [r["final_pred"] for r in b],
                                 lambda g, q: M.f1(g, q, self.labels), n_boot=1000, seed=self.seed)}

        # test-set sweeps: FOR THE PARETO FIGURE ONLY (tau was chosen on validation)
        sweeps = {}
        for name, c in conds.items():
            if c.get("policy") != "confidence":
                continue
            s1 = test[c["stage1"]]
            bank = self.bank(c["stage1"], c["variant"], "test")
            conf = calibrated_conf(s1, self.labels, self._scaler(c["stage1"], tune["temperature"]))
            gold = [r["gold"] for r in s1]
            pts = []
            for t in [x["threshold"] for x in tune["conditions"][name]["sweep"]][::4]:
                recs = decide(s1, bank, conf < t, conf, revert=c.get("revert", False), condition=name,
                              model_cfg=self.cfg["model"])
                pts.append({"tau": t, "f1": M.f1(gold, [r["final_pred"] for r in recs], self.labels),
                            "mean_calls": float(np.mean([r["calls"] for r in recs]))})
            sweeps[name] = pts

        out = {"meta": self._meta(), "labels": self.labels, "conditions": results,
               "significance_vs": ref, "significance": sig, "test_sweeps_for_plot_only": sweeps,
               "temperature": tune["temperature"], "pattern_priorities": self.pattern_priorities()}
        write_json(p, out)
        self._done.add(p)
        self.figures(out, tune)
        return out

    def figures(self, out: dict, tune: dict) -> None:
        fig = self.dir / "figures"
        fig.mkdir(exist_ok=True)
        pts = {n: {"mean_calls": r["efficiency"]["mean_calls"], "f1": r["classification"]["f1"]}
               for n, r in out["conditions"].items() if n.startswith("C")}
        curves = {n: s for n, s in out["test_sweeps_for_plot_only"].items() if n in ("C3", "C4")}
        plots.pareto(curves, pts, f"{self.dataset} seed {self.seed}: F1 vs LLM calls", fig / "pareto.png")
        cal = tune["calibration_val"]["fbicl"]
        plots.reliability({"raw": cal["reliability_raw"], f"T={cal['T']:.2f}": cal["reliability_cal"]},
                          f"{self.dataset}: stage-1 calibration (val)", fig / "reliability.png")
        if "C1" in out["conditions"] and "C4" in out["conditions"]:
            plots.confusion_pair({k: out["conditions"][k]["confusion"] for k in ("C1", "C4")}, self.labels,
                                 f"{self.dataset} seed {self.seed}", fig / "confusion_C1_C4.png")

    # ---------------- all ----------------
    def run_all(self) -> dict:
        self.splits()
        self.pool_records()
        for k in STAGE1_KINDS:
            for s in SPLITS:
                self.stage1(k, s)
        self.pattern_priorities()
        for kind, variant in sorted(self.needed_banks()):
            for s in SPLITS:
                self.bank(kind, variant, s)
        self.tuned()
        return self.evaluate()

    # ---------------- extras ----------------
    def online_controller(self, condition: str = "C4"):
        """Deployable controller from this run's artefacts (demo / qualitative analysis)."""
        from .controller.online import AdaptiveController

        c = self.cfg["conditions"][condition]
        tune = self.tuned()
        return AdaptiveController(
            self.spec, self.llm, self.builder("fbicl"), self.refine_builder(),
            tau=tune["conditions"][condition]["threshold"], temperature=tune["temperature"]["fbicl"],
            variant=self.cfg["refine"]["variants"][c["variant"]], revert=c.get("revert", True), seed=self.seed,
        )

    def verbalized_ablation(self, n: int = 300) -> dict:
        """A1 ablation: verbalised confidence vs label probabilities on validation."""
        from .confidence.core import parse_verbalized
        from .prompts.templates import format_verbalized

        rows = self.stage1("fbicl", "val")[:n]
        conf_v, correct_v, parsed = [], [], 0
        for r in rows:
            g = self.llm.generate(format_verbalized(self.spec, r["text"]), max_new_tokens=40)
            lab, c = parse_verbalized(g.text, self.labels)
            if lab is None or c is None:
                continue
            parsed += 1
            conf_v.append(c)
            correct_v.append(lab == r["gold"])
        P = probs_matrix(rows, self.labels)
        correct_p = np.array([self.labels[i] == r["gold"] for i, r in zip(P.argmax(1), rows)])
        out = {
            "n": len(rows), "parsed": parsed,
            "verbalized": {"ece": M.ece(np.array(conf_v), np.array(correct_v)) if conf_v else None,
                           "error_auroc": M.error_auroc(np.array(conf_v), np.array(correct_v)) if conf_v else None},
            "probability": {"ece": M.ece(P.max(1), correct_p), "error_auroc": M.error_auroc(P.max(1), correct_p)},
        }
        write_json(self.dir / "verbalized_ablation.json", out)
        return out
