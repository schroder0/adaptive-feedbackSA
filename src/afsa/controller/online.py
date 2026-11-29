"""Online adaptive controller: the deployable form of condition C4 (used by the demo).

It loads the artefacts a finished run produced (pool prior predictions, temperature, tau, active
patterns) and handles one review at a time with at most two LLM calls.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from ..confidence.core import TemperatureScaler, features
from ..feedback_icl.core import FeedbackICLBuilder
from ..llm.base import LLM
from ..types import TaskSpec
from .refine import RefinePromptBuilder


@dataclass
class Trace:
    text: str
    stage1_pred: str
    stage1_probs: dict
    confidence: float
    tau: float
    triggered: bool
    patterns: list
    routes: list | None
    refined_pred: str | None
    refined_probs: dict | None
    reverted: bool
    final_pred: str
    calls: int
    latency_s: float
    stage1_prompt: str
    refine_prompt: str | None

    def to_dict(self) -> dict:
        return asdict(self)


class AdaptiveController:
    def __init__(self, spec: TaskSpec, llm: LLM, fbicl: FeedbackICLBuilder, refiner: RefinePromptBuilder,
                 tau: float, temperature: float = 1.0, variant: dict | None = None, revert: bool = True, seed: int = 0):
        self.spec, self.llm, self.fbicl, self.refiner = spec, llm, fbicl, refiner
        self.tau, self.scaler, self.revert, self.seed = tau, TemperatureScaler(temperature), revert, seed
        self.variant = variant or {"mode": "pattern", "demos": 2, "show_initial": True}

    def __call__(self, text: str) -> Trace:
        t0 = time.perf_counter()
        p1, _ = self.fbicl.build(text, self.seed)
        r1 = self.llm.score(p1, self.spec.labels)
        conf = max(self.scaler.transform_dict(r1.label_probs).values())
        built = self.refiner.build(text, r1.pred, self.variant, self.seed)
        trace = Trace(text=text, stage1_pred=r1.pred, stage1_probs=r1.label_probs, confidence=conf, tau=self.tau,
                      triggered=conf < self.tau, patterns=built["patterns"], routes=None, refined_pred=None,
                      refined_probs=None, reverted=False, final_pred=r1.pred, calls=1, latency_s=0.0,
                      stage1_prompt=p1, refine_prompt=None)
        if trace.triggered:
            r2 = self.llm.score(built["prompt"], self.spec.labels)
            trace.calls = 2
            trace.routes, trace.refined_pred, trace.refined_probs = built["routes"], r2.pred, r2.label_probs
            trace.refine_prompt = built["prompt"]
            if self.revert and r2.pred != r1.pred and features(r2.label_probs)["conf"] < features(r1.label_probs)["conf"]:
                trace.reverted = True
            else:
                trace.final_pred = r2.pred
        trace.latency_s = time.perf_counter() - t0
        return trace
