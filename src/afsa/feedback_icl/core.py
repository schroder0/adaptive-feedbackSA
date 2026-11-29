"""Base paper (Xu et al., 2024): prior predictions on the pool, Pc/Pw sub-pools, feedback prompts.

Step 1  predict_pool          -> prior prediction y' for every candidate (plain ICL, 4 random demos)
Step 2  PoolRecords.pc / .pw  -> correct / wrong sub-pools (feedback text attached at prompt time)
Step 3  FeedbackICLBuilder    -> k/2 demos from Pw then k/2 from Pc, each block by descending relevance
"""
from __future__ import annotations

import logging
import random
from collections.abc import Iterable

from tqdm.auto import tqdm

from ..llm.base import LLM
from ..prompts.templates import FeedbackDemo, format_feedback_icl, format_icl
from ..retrieval.retrievers import Retriever
from ..types import Example, TaskSpec
from ..utils import stable_hash

log = logging.getLogger(__name__)


def _batched(items: list, n: int) -> Iterable[list]:
    for i in range(0, len(items), n):
        yield items[i:i + n]


def score_prompts(llm: LLM, prompts: list[str], labels: list[str], batch_size: int, desc: str = "") -> list:
    out = []
    for chunk in tqdm(list(_batched(prompts, batch_size)), desc=desc, leave=False, disable=not desc):
        out.extend(llm.score_batch(chunk, labels))
    return out


# ---------------- step 1 + 2 ----------------
def predict_pool(pool: list[Example], spec: TaskSpec, llm: LLM, k: int = 4, seed: int = 0,
                 batch_size: int = 8) -> list[dict]:
    """Prior predictions: each pool example is a target, 4 OTHER random pool examples are demos."""
    prompts, demo_ids = [], []
    for i, ex in enumerate(pool):
        rng = random.Random(stable_hash(seed, ex.id, "pool-demos"))
        others = [j for j in range(len(pool)) if j != i]
        picks = rng.sample(others, min(k, len(others)))
        demo_ids.append([pool[j].id for j in picks])
        prompts.append(format_icl(spec, [(pool[j].text, pool[j].label) for j in picks], ex.text))
    results = score_prompts(llm, prompts, spec.labels, batch_size, desc="pool prior predictions")
    records = []
    for ex, r, d in zip(pool, results, demo_ids):
        records.append({
            "id": ex.id, "text": ex.text, "label": ex.label, "prior_pred": r.pred,
            "prior_probs": r.label_probs, "correct": r.pred == ex.label, "demo_ids": d,
            "input_tokens": r.input_tokens, "latency_s": r.latency_s,
        })
    n_wrong = sum(not r["correct"] for r in records)
    log.info("pool prior accuracy %.3f (|Pc|=%d, |Pw|=%d)", 1 - n_wrong / len(records), len(records) - n_wrong, n_wrong)
    return records


def subpools(records: list[dict]) -> tuple[list[int], list[int]]:
    pc = [i for i, r in enumerate(records) if r["correct"]]
    pw = [i for i, r in enumerate(records) if not r["correct"]]
    return pc, pw


def to_demo(r: dict) -> FeedbackDemo:
    return FeedbackDemo(text=r["text"], prediction=r["prior_pred"], label=r["label"], correct=r["correct"])


# ---------------- step 3 ----------------
class ICLBuilder:
    """Conventional ICL with the same retriever (condition C0)."""

    def __init__(self, spec: TaskSpec, pool: list[Example], retriever: Retriever, k: int = 4):
        self.spec, self.pool, self.retriever, self.k = spec, pool, retriever, k
        self.all_idx = list(range(len(pool)))

    def build(self, text: str, seed: int = 0) -> tuple[str, list[str]]:
        idx = self.retriever.rank(text, self.all_idx, self.k, seed)
        demos = [(self.pool[i].text, self.pool[i].label) for i in idx]
        return format_icl(self.spec, demos, text), [self.pool[i].id for i in idx]


class FeedbackICLBuilder:
    """The paper's feedback-driven prompt (condition C1 and stage 1 of C2-C6)."""

    def __init__(self, spec: TaskSpec, records: list[dict], retriever: Retriever, k: int = 4,
                 wrong_ratio: float = 0.5, feedback: str = "fc1fa1"):
        self.spec, self.records, self.retriever = spec, records, retriever
        self.k, self.wrong_ratio, self.feedback = k, wrong_ratio, feedback
        self.pc, self.pw = subpools(records)
        if not self.pw:
            log.warning("Pw is empty: the LLM got every pool example right; prompts fall back to Pc only")

    def counts(self) -> tuple[int, int]:
        n_w = min(round(self.k * self.wrong_ratio), len(self.pw))
        n_c = min(self.k - n_w, len(self.pc))
        n_w = min(self.k - n_c, len(self.pw))
        return n_w, n_c

    def build(self, text: str, seed: int = 0) -> tuple[str, list[str]]:
        n_w, n_c = self.counts()
        w = self.retriever.rank(text, self.pw, n_w, seed) if n_w else []
        c = self.retriever.rank(text, self.pc, n_c, seed) if n_c else []
        demos = [to_demo(self.records[i]) for i in w + c]  # Pw block first, then Pc
        return format_feedback_icl(self.spec, demos, text, self.feedback), [self.records[i]["id"] for i in w + c]


def run_stage1(kind: str, examples: list[Example], builder, llm: LLM, spec: TaskSpec, seed: int,
               batch_size: int = 8) -> list[dict]:
    prompts, demo_ids = [], []
    for ex in examples:
        p, d = builder.build(ex.text, seed)
        prompts.append(p)
        demo_ids.append(d)
    results = score_prompts(llm, prompts, spec.labels, batch_size, desc=f"stage1 {kind}")
    return [
        {
            "id": ex.id, "text": ex.text, "gold": ex.label, "kind": kind, "pred": r.pred,
            "probs": r.label_probs, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
            "latency_s": r.latency_s, "demo_ids": d, "extra": r.extra,
        }
        for ex, r, d in zip(examples, results, demo_ids)
    ]
