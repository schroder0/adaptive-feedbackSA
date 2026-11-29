"""Core data types shared across the package."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Example:
    id: str
    text: str
    label: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> Example:
        return Example(id=str(d["id"]), text=d["text"], label=d["label"], meta=d.get("meta", {}))


@dataclass
class ScoreResult:
    """Output of one label-scoring LLM call: a probability for every allowed label."""

    label_probs: dict[str, float]
    input_tokens: int = 0
    output_tokens: int = 1
    latency_s: float = 0.0
    cached: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def pred(self) -> str:
        return max(self.label_probs, key=self.label_probs.get)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> ScoreResult:
        return ScoreResult(
            label_probs=dict(d["label_probs"]),
            input_tokens=int(d.get("input_tokens", 0)),
            output_tokens=int(d.get("output_tokens", 1)),
            latency_s=float(d.get("latency_s", 0.0)),
            cached=bool(d.get("cached", False)),
            extra=dict(d.get("extra", {})),
        )


@dataclass
class TaskSpec:
    """What the LLM is asked to do for one dataset."""

    name: str
    labels: list[str]
    instruction: str
    max_words: int = 256

    def probs_vector(self, label_probs: dict[str, float]) -> list[float]:
        return [float(label_probs.get(lab, 0.0)) for lab in self.labels]
