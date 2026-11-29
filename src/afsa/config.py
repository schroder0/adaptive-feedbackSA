"""Config loading. Configs are plain YAML -> dicts; a few typed views on top."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .types import TaskSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASETS = REPO_ROOT / "configs" / "datasets.yaml"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_dataset_specs(path: str | Path | None = None) -> dict[str, dict]:
    return load_yaml(path or DEFAULT_DATASETS)


def dataset_spec(name: str, path: str | Path | None = None) -> dict:
    specs = load_dataset_specs(path)
    if name not in specs:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(specs)}")
    spec = dict(specs[name])
    spec["name"] = name
    return spec


def task_spec(name: str, path: str | Path | None = None) -> TaskSpec:
    s = dataset_spec(name, path)
    return TaskSpec(name=name, labels=list(s["labels"]), instruction=s["instruction"], max_words=s.get("max_words", 256))


def deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_experiment(path: str | Path) -> dict[str, Any]:
    """Load an experiment YAML. `base: other.yaml` (relative to this file) inherits and overrides."""
    cfg = load_yaml(path)
    if "base" in cfg:
        base = load_experiment(Path(path).parent / cfg.pop("base"))
        base.pop("_path", None)
        cfg = deep_merge(base, cfg)
    for key in ("name", "model", "data", "icl", "refine", "tune", "conditions"):
        if key not in cfg:
            raise ValueError(f"experiment config {path} is missing '{key}'")
    cfg.setdefault("runs_dir", "runs")
    cfg.setdefault("seeds", [0])
    cfg.setdefault("compare_to", "C4")
    cfg["_path"] = str(path)
    return cfg


def run_dir(cfg: dict, dataset: str, seed: int) -> Path:
    d = Path(cfg["runs_dir"]) / cfg["name"] / dataset / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def splits_dir(cfg: dict, dataset: str, seed: int) -> Path:
    """Splits depend only on data settings + seed, so they are shared across experiments."""
    d = cfg["data"]
    tag = f"pool{d['pool_size']}_val{d['val_size']}_test{d['test_size']}"
    p = Path(cfg.get("splits_root", "data/splits")) / dataset / tag / f"seed{seed}"
    p.mkdir(parents=True, exist_ok=True)
    return p
