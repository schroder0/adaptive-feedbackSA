"""Stage 2: targeted refinement prompts (A3: pattern-matched demos from the paper's wrong pool Pw)."""
from __future__ import annotations

from ..feedback_icl.core import score_prompts, subpools, to_demo
from ..llm.base import LLM
from ..patterns.rules import detect, select_routes
from ..prompts.templates import format_refine
from ..retrieval.retrievers import Retriever
from ..types import TaskSpec


class RefinePromptBuilder:
    def __init__(self, spec: TaskSpec, pool_records: list[dict], retriever: Retriever,
                 active: list[str] | None = None, max_routes: int = 2, feedback: str = "fc1fa1"):
        self.spec, self.records, self.retriever = spec, pool_records, retriever
        self.active, self.max_routes, self.feedback = active, max_routes, feedback
        _, self.pw = subpools(pool_records)
        self.pool_patterns = [set(detect(r["text"]).patterns) for r in pool_records]

    def _demos(self, text: str, routes: list[str], n: int, seed: int) -> list[int]:
        if n <= 0 or not self.pw:
            return []
        match = [i for i in self.pw if self.pool_patterns[i] & set(routes)]
        picked = self.retriever.rank(text, match, n, seed) if match else []
        if len(picked) < n:  # fill with other Pw examples
            rest = [i for i in self.pw if i not in picked]
            picked += self.retriever.rank(text, rest, n - len(picked), seed)
        return picked

    def build(self, text: str, initial: str, variant: dict, seed: int = 0) -> dict:
        patterns = detect(text).patterns
        routes = None if variant["mode"] == "generic" else select_routes(patterns, self.active, self.max_routes)
        demo_idx = self._demos(text, routes or ["other"], int(variant.get("demos", 0)), seed)
        prompt = format_refine(
            self.spec, text,
            initial if variant.get("show_initial", True) else None,
            routes,
            [to_demo(self.records[i]) for i in demo_idx],
            self.feedback,
        )
        return {"prompt": prompt, "routes": routes or ["generic"], "patterns": patterns,
                "demo_ids": [self.records[i]["id"] for i in demo_idx]}


def run_refine_bank(stage1_rows: list[dict], builder: RefinePromptBuilder, variant_name: str, variant: dict,
                    llm: LLM, spec: TaskSpec, seed: int, batch_size: int = 8) -> list[dict]:
    """Refinement result for EVERY item (so all conditions/taus are exact lookups). Accounting later
    counts a call only when a router actually triggers it."""
    built = [builder.build(r["text"], r["pred"], variant, seed) for r in stage1_rows]
    results = score_prompts(llm, [b["prompt"] for b in built], spec.labels, batch_size, desc=f"refine {variant_name}")
    return [
        {"id": r["id"], "variant": variant_name, "routes": b["routes"], "patterns": b["patterns"],
         "demo_ids": b["demo_ids"], "pred": res.pred, "probs": res.label_probs, "input_tokens": res.input_tokens,
         "output_tokens": res.output_tokens, "latency_s": res.latency_s}
        for r, b, res in zip(stage1_rows, built, results)
    ]
