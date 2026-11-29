"""Leak-free splits: candidate pool, validation, test.

* pool  : label-balanced sample of the training split (paper: 300)
* val   : disjoint sample of the training split (temperature, tau, router, prompt choice)
* test  : sample of the test split, FIXED across seeds (only the pool/val vary by seed)
Texts duplicated across splits are removed from pool/val so test labels never leak.
"""
from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

from ..types import Example
from ..utils import normalize_text, read_json, read_jsonl, sha256_file, write_json, write_jsonl


def balanced_sample(examples: list[Example], n: int, labels: list[str], rng: random.Random) -> list[Example]:
    by_label: dict[str, list[Example]] = defaultdict(list)
    for e in examples:
        by_label[e.label].append(e)
    for v in by_label.values():
        rng.shuffle(v)
    per = n // len(labels)
    chosen: list[Example] = []
    for lab in labels:
        chosen.extend(by_label[lab][:per])
    chosen_ids = {e.id for e in chosen}
    rest = [e for e in examples if e.id not in chosen_ids]
    rng.shuffle(rest)
    chosen.extend(rest[: n - len(chosen)])  # fill if a class is short or n % L != 0
    rng.shuffle(chosen)
    return chosen


def make_splits(
    train: list[Example],
    test: list[Example],
    labels: list[str],
    pool_size: int,
    val_size: int,
    test_size: int,
    seed: int,
    test_seed: int = 1234,
) -> dict[str, list[Example]]:
    test_rng = random.Random(test_seed)
    test = list(test)
    test_rng.shuffle(test)
    test = test[:test_size]
    test_texts = {normalize_text(e.text) for e in test}

    rng = random.Random(seed)
    train = [e for e in train if normalize_text(e.text) not in test_texts]
    pool = balanced_sample(train, pool_size, labels, rng)
    pool_ids = {e.id for e in pool}
    pool_texts = {normalize_text(e.text) for e in pool}
    rest = [e for e in train if e.id not in pool_ids and normalize_text(e.text) not in pool_texts]
    rng.shuffle(rest)
    val = rest[:val_size]
    splits = {"pool": pool, "val": val, "test": test}
    check_no_leak(splits)
    return splits


def check_no_leak(splits: dict[str, list[Example]]) -> None:
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ids = {e.id for e in splits[a]} & {e.id for e in splits[b]}
            txt = {normalize_text(e.text) for e in splits[a]} & {normalize_text(e.text) for e in splits[b]}
            if ids or txt:
                raise AssertionError(f"leak between {a} and {b}: {len(ids)} ids, {len(txt)} texts")


def save_splits(splits: dict[str, list[Example]], out_dir: str | Path, info: dict) -> dict:
    out_dir = Path(out_dir)
    manifest = {"info": info, "files": {}}
    for name, exs in splits.items():
        p = out_dir / f"{name}.jsonl"
        write_jsonl(p, (e.to_dict() for e in exs))
        counts: dict[str, int] = defaultdict(int)
        for e in exs:
            counts[e.label] += 1
        manifest["files"][name] = {"n": len(exs), "sha256": sha256_file(p), "label_counts": dict(counts)}
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def load_splits(out_dir: str | Path) -> dict[str, list[Example]]:
    out_dir = Path(out_dir)
    manifest = read_json(out_dir / "manifest.json")
    splits = {}
    for name, meta in manifest["files"].items():
        p = out_dir / f"{name}.jsonl"
        if sha256_file(p) != meta["sha256"]:
            raise RuntimeError(f"{p} changed since it was frozen (hash mismatch)")
        splits[name] = [Example.from_dict(d) for d in read_jsonl(p)]
    return splits
