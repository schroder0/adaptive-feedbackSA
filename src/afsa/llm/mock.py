"""Deterministic mock LLM for offline tests and smoke runs. NOT a model of real LLM behaviour.

It reads the last "Sentence:" in the prompt and scores it with the lexicon. Stage-1 prompts handle
negation / contrast / sarcasm poorly; refinement prompts that *name* a phenomenon handle it, generic
refinement handles each about half the time. That is enough to exercise every code path
(confidence, gate, routes, revert rule, metrics) with non-trivial numbers.
"""
from __future__ import annotations

import re

from ..patterns.lexicon import CONTRAST, NEGATIVE, NEGATORS, POSITIVE, SARCASM_PHRASES
from ..types import ScoreResult
from ..utils import stable_hash
from .base import LLM, GenResult, normalise

_WORD = re.compile(r"[a-z']+")


def _target(prompt: str) -> str:
    idx = prompt.rfind("Sentence:")
    if idx < 0:
        return prompt
    return prompt[idx + len("Sentence:"):].split("\n", 1)[0].strip()


def lexicon_score(text: str, negation: bool, contrast: bool, sarcasm: bool) -> tuple[float, int, int]:
    low = text.lower()
    if sarcasm and any(p in low for p in SARCASM_PHRASES):
        return -2.0, 0, 2
    words = _WORD.findall(low)
    cut = None
    if contrast:
        for i, w in enumerate(words):
            if w in {c for c in CONTRAST if " " not in c}:
                cut = i
    s, npos, nneg = 0.0, 0, 0
    for i, w in enumerate(words):
        pol = 1.0 if w in POSITIVE else -1.0 if w in NEGATIVE else 0.0
        if not pol:
            continue
        if negation and any(x in NEGATORS for x in words[max(0, i - 3):i]):
            pol = -pol * 0.8
        if cut is not None:
            pol *= 2.0 if i > cut else 0.5
        s += pol
        npos += pol > 0
        nneg += pol < 0
    return s, npos, nneg


class MockLLM(LLM):
    def __init__(self, model_name: str = "mock-lexicon", noise: float = 0.5, sharpness: float = 1.6, **_: object):
        self.model_id = model_name
        self.noise = noise
        self.sharpness = sharpness

    def signature(self) -> dict:
        return {"model_id": self.model_id, "noise": self.noise, "sharpness": self.sharpness}

    def score(self, prompt: str, labels: list[str]) -> ScoreResult:
        text = _target(prompt)
        low_prompt = prompt.lower()
        refine = "re-evaluate" in low_prompt
        feedback = "you are wrong" in low_prompt
        coin = lambda tag: stable_hash(text, tag) % 100
        if refine:
            neg = "negation" in low_prompt or coin("gn") < 50
            con = "contrast" in low_prompt or "aspect" in low_prompt or coin("gc") < 50
            sar = "sarcas" in low_prompt or coin("gs") < 50
        else:
            neg = feedback and coin("fn") < 40
            con = feedback and coin("fc") < 40
            sar = False
        s, npos, nneg = lexicon_score(text, neg, con, sar)
        jitter = ((stable_hash(text, prompt[:64], "noise") % 1000) / 1000 - 0.5) * 2 * self.noise
        s += jitter
        low = {lab.lower(): lab for lab in labels}
        if {"positive", "negative"} <= set(low):
            logits = {low["positive"]: s, low["negative"]: -s}
            if "neutral" in low:
                logits[low["neutral"]] = 1.0 - 0.9 * abs(s)
            if "mixed" in low:
                logits[low["mixed"]] = (1.2 if npos and nneg else -1.0) - 0.3 * abs(s)
        else:  # e.g. emotion labels: deterministic pseudo-random preferences
            logits = {lab: ((stable_hash(text, lab) % 1000) / 1000) * 3 for lab in labels}
        logits = {k: v * self.sharpness for k, v in logits.items()}
        n_tok = max(1, len(prompt) // 4)
        return ScoreResult(label_probs=normalise(logits), input_tokens=n_tok, output_tokens=1,
                           latency_s=0.02 + n_tok * 2e-5)

    def generate(self, prompt: str, max_new_tokens: int = 128) -> GenResult:
        return GenResult(text='{"label": "neutral", "confidence": 0.5}', input_tokens=len(prompt) // 4,
                         output_tokens=12, latency_s=0.05)

