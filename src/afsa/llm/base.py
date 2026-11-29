"""LLM interface. Every backend returns label probabilities (not just text), so confidence is free."""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..types import ScoreResult


@dataclass
class GenResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    cached: bool = False


class LLM(ABC):
    model_id: str = "unknown"

    @abstractmethod
    def score(self, prompt: str, labels: list[str]) -> ScoreResult:
        """One call: probability of each label as the answer to `prompt` (label-constrained decoding)."""

    def score_batch(self, prompts: list[str], labels: list[str]) -> list[ScoreResult]:
        return [self.score(p, labels) for p in prompts]

    def generate(self, prompt: str, max_new_tokens: int = 128) -> GenResult:
        raise NotImplementedError(f"{type(self).__name__} does not implement generate()")

    def signature(self) -> dict:
        """Everything that changes outputs; part of the cache key."""
        return {"model_id": self.model_id}


def normalise(scores: dict[str, float], log_space: bool = True) -> dict[str, float]:
    """Turn per-label (log-)scores into probabilities that sum to 1."""
    if log_space:
        m = max(scores.values())
        exps = {k: math.exp(v - m) for k, v in scores.items()}
    else:
        exps = {k: max(v, 0.0) for k, v in scores.items()}
    z = sum(exps.values())
    if z <= 0:
        return {k: 1.0 / len(scores) for k in scores}
    return {k: v / z for k, v in exps.items()}
