"""Command-line entry point: `afsa <command> --exp configs/exp_main.yaml --datasets sst2 --seeds 0 1 2`.

Commands map to the execution-plan phases:
  splits            Phase 1   frozen leak-free splits
  pool              Phase 3   prior predictions on the candidate pool (Pc / Pw)
  stage1            Phase 3   ICL and Feedback-ICL on val + test
  patterns          Phase 5   pattern error priorities on validation (A4)
  refine            Phase 5/6 refinement banks for every variant the conditions need
  tune              Phase 7   temperature, tau, learned router (validation only)
  evaluate          Phase 7/8 conditions C0-C6 + ablations on test, significance, figures
  all               everything above, in order (resumable)
  report            aggregate all datasets/seeds of an experiment into summary tables
  detector-sample   export validation reviews for hand-tagging patterns
  detector-eval     precision / recall of the pattern detector against hand tags
  verbalized        verbalised-confidence ablation on validation
  classify          run the online controller (C4) on a single review
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_experiment
from .utils import setup_logging


def _runs(args):
    from .pipeline import Run

    cfg = load_experiment(args.exp)
    seeds = args.seeds if args.seeds else cfg["seeds"]
    for ds in args.datasets:
        for seed in seeds:
            yield Run(cfg, ds, int(seed), force=args.force)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="afsa", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["splits", "pool", "stage1", "patterns", "refine", "tune", "evaluate", "all",
                                        "report", "detector-sample", "detector-eval", "verbalized", "classify"])
    ap.add_argument("--exp", default="configs/exp_main.yaml")
    ap.add_argument("--datasets", nargs="+", default=["sst2"])
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--force", action="store_true", help="recompute even if outputs exist")
    ap.add_argument("--n", type=int, default=200, help="sample size for detector-sample / verbalized")
    ap.add_argument("--tags", help="hand-tagged CSV for detector-eval")
    ap.add_argument("--text", help="review text for classify")
    ap.add_argument("--log", default="INFO")
    args = ap.parse_args(argv)
    setup_logging(args.log)

    if args.command == "report":
        from .eval.report import summarize

        cfg = load_experiment(args.exp)
        exp_dir = Path(cfg["runs_dir"]) / cfg["name"]
        df, md = summarize(exp_dir)
        out = exp_dir / "report"
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "all_runs.csv", index=False)
        (out / "summary.md").write_text(md, encoding="utf-8")
        print(md)
        print(f"\nwrote {out / 'summary.md'} and {out / 'all_runs.csv'}")
        return 0

    if args.command == "detector-eval":
        from .eval.detector import evaluate_tags

        if not args.tags:
            ap.error("--tags is required")
        print(evaluate_tags(args.tags).to_string(index=False))
        return 0

    for run in _runs(args):
        tag = f"[{run.dataset} seed{run.seed}]"
        if args.command == "splits":
            sp = run.splits()
            print(tag, {k: len(v) for k, v in sp.items()})
        elif args.command == "pool":
            recs = run.pool_records()
            print(tag, f"pool prior accuracy {sum(r['correct'] for r in recs) / len(recs):.3f}")
        elif args.command == "stage1":
            for k in ("icl", "fbicl"):
                for s in ("val", "test"):
                    run.stage1(k, s)
            print(tag, "stage-1 done")
        elif args.command == "patterns":
            print(tag, json.dumps(run.pattern_priorities(), indent=1))
        elif args.command == "refine":
            for kind, variant in sorted(run.needed_banks()):
                for s in ("val", "test"):
                    run.bank(kind, variant, s)
            print(tag, "refinement banks done")
        elif args.command == "tune":
            t = run.tuned()
            print(tag, json.dumps({"temperature": t["temperature"],
                                   "thresholds": {k: v["threshold"] for k, v in t["conditions"].items()}}))
        elif args.command in ("evaluate", "all"):
            m = run.run_all() if args.command == "all" else run.evaluate()
            for c, r in m["conditions"].items():
                print(f"{tag} {c:11s} F1={r['classification']['f1'] * 100:6.2f}  "
                      f"calls={r['efficiency']['mean_calls']:.2f}  trig={r['efficiency']['trigger_rate'] * 100:5.1f}%")
        elif args.command == "detector-sample":
            from .eval.detector import export_sample

            out = run.dir / "detector_sample.csv"
            export_sample(run.stage1("fbicl", "val"), args.n, str(out), run.seed)
            print(tag, f"wrote {out}; fill the 0/1 columns, then run detector-eval --tags {out}")
        elif args.command == "verbalized":
            print(tag, json.dumps(run.verbalized_ablation(args.n), indent=1))
        elif args.command == "classify":
            if not args.text:
                ap.error("--text is required")
            print(json.dumps(run.online_controller()(args.text).to_dict(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
