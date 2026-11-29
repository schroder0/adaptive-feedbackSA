from collections import Counter

import pytest

from afsa.data import toy
from afsa.data.splits import check_no_leak, load_splits, make_splits, save_splits
from afsa.types import Example


def test_no_overlap_and_sizes(splits):
    check_no_leak(splits)
    assert len(splits["pool"]) == 90 and len(splits["val"]) == 120 and len(splits["test"]) == 150


def test_pool_is_label_balanced(splits, spec):
    counts = Counter(e.label for e in splits["pool"])
    assert set(counts) == set(spec.labels)
    assert max(counts.values()) - min(counts.values()) <= 1


def test_test_split_fixed_across_seeds(spec):
    train, test = toy.generate(600, 200, seed=0)
    a = make_splits(train, test, spec.labels, 90, 120, 150, seed=0)
    b = make_splits(train, test, spec.labels, 90, 120, 150, seed=1)
    assert [e.id for e in a["test"]] == [e.id for e in b["test"]]
    assert [e.id for e in a["pool"]] != [e.id for e in b["pool"]]


def test_duplicate_text_removed_from_pool():
    train = [Example(f"t{i}", f"text {i}", "positive" if i % 2 else "negative") for i in range(50)]
    test = [Example("x0", "TEXT 3", "positive")]  # same text as t3 after normalisation
    sp = make_splits(train, test, ["negative", "positive"], 20, 10, 1, seed=0)
    assert all(e.id != "t3" for e in sp["pool"] + sp["val"])


def test_leak_detected():
    e = Example("a", "same", "positive")
    with pytest.raises(AssertionError):
        check_no_leak({"pool": [e], "test": [Example("b", "same", "negative")]})


def test_frozen_hash_roundtrip(tmp_path, splits):
    save_splits(splits, tmp_path, {"x": 1})
    again = load_splits(tmp_path)
    assert [e.id for e in again["val"]] == [e.id for e in splits["val"]]
    (tmp_path / "val.jsonl").write_text("tampered\n")
    with pytest.raises(RuntimeError):
        load_splits(tmp_path)
