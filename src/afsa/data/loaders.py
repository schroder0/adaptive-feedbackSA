"""Dataset loaders: Hugging Face, local JSONL/CSV, or the offline toy generator."""
from __future__ import annotations

import logging
from pathlib import Path

from ..types import Example
from ..utils import read_jsonl, truncate_words
from . import toy

log = logging.getLogger(__name__)


def _map_label(raw, label_map: dict | None, labels: list[str]) -> str | None:
    if label_map is None:
        return raw if raw in labels else None
    # YAML may parse keys as int or str; try both
    for key in (raw, str(raw)):
        if key in label_map:
            return label_map[key]
    try:
        return label_map.get(int(raw))
    except (TypeError, ValueError):
        return None


def load_split(spec: dict, which: str) -> list[Example]:
    """Load `which` in {"train", "test"} for a dataset spec from configs/datasets.yaml."""
    source = spec.get("source", "hf")
    labels = spec["labels"]
    if source == "toy":
        train, test = toy.generate(spec.get("toy_train_size", 900), spec.get("toy_test_size", 300), seed=0)
        return train if which == "train" else test

    if source == "hf":
        from datasets import load_dataset  # lazy: optional dependency

        split_name = spec["train_split"] if which == "train" else spec["test_split"]
        ds = load_dataset(spec["hf_path"], spec.get("hf_config"), split=split_name)
        raw_rows = ((i, r[spec["text_field"]], r[spec["label_field"]]) for i, r in enumerate(ds))
    elif source in ("jsonl", "csv"):
        path = Path(spec[f"{which}_path"])
        if source == "jsonl":
            rows = read_jsonl(path)
        else:
            import pandas as pd

            rows = pd.read_csv(path).to_dict("records")
        raw_rows = ((r.get("id", i), r[spec["text_field"]], r[spec["label_field"]]) for i, r in enumerate(rows))
    else:
        raise ValueError(f"unknown source {source!r}")

    out, dropped = [], 0
    for idx, text, raw in raw_rows:
        lab = _map_label(raw, spec.get("label_map"), labels)
        if lab is None or not isinstance(text, str) or not text.strip():
            dropped += 1
            continue
        out.append(Example(id=f"{which}-{idx}", text=truncate_words(text.strip(), spec.get("max_words")), label=lab))
    if dropped:
        log.info("%s/%s: dropped %d rows (unmapped label or empty text)", spec.get("name"), which, dropped)
    return out
