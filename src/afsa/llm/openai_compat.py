"""OpenAI-compatible chat backend (OpenAI, vLLM server, any provider with an OpenAI-style API).

Label probabilities come from the first output token's top log-probs, mapped to labels by prefix.
If the endpoint returns no log-probs the result is one-hot and flagged `no_logprobs` -- do not use
such runs for the confidence study without saying so.
"""
from __future__ import annotations

import math
import os
import time

from ..types import ScoreResult
from .base import LLM, GenResult, normalise
from .hf_local import DEFAULT_SYSTEM


class OpenAICompatLLM(LLM):
    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        top_logprobs: int = 20,
        system_prompt: str | None = DEFAULT_SYSTEM,
        max_retries: int = 6,
        **_: object,
    ):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=os.environ.get(api_key_env, "EMPTY"))
        self.model_id = model_name
        self.base_url = base_url
        self.top_logprobs = top_logprobs
        self.system_prompt = system_prompt
        self.max_retries = max_retries

    def signature(self) -> dict:
        return {"model_id": self.model_id, "base_url": self.base_url, "system": self.system_prompt}

    def _messages(self, prompt: str) -> list[dict]:
        msgs = [{"role": "system", "content": self.system_prompt}] if self.system_prompt else []
        return msgs + [{"role": "user", "content": prompt}]

    def _call(self, **kwargs):
        delay = 1.0
        for attempt in range(self.max_retries):
            try:
                return self.client.chat.completions.create(model=self.model_id, **kwargs)
            except Exception:  # rate limits / transient errors
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 30)

    @staticmethod
    def map_top_logprobs(tops: list[tuple[str, float]], labels: list[str]) -> dict[str, float]:
        mass = {lab: 0.0 for lab in labels}
        for tok, lp in tops:
            t = tok.strip().lower()
            if not t:
                continue
            hits = [lab for lab in labels if lab.lower().startswith(t) or t.startswith(lab.lower())]
            if len(hits) == 1:
                mass[hits[0]] += math.exp(lp)
        return mass

    def score(self, prompt: str, labels: list[str]) -> ScoreResult:
        t0 = time.perf_counter()
        resp = self._call(
            messages=self._messages(prompt), max_tokens=1, temperature=0,
            logprobs=True, top_logprobs=self.top_logprobs,
        )
        dt = time.perf_counter() - t0
        choice = resp.choices[0]
        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
        extra: dict = {}
        content = getattr(choice, "logprobs", None)
        if content and content.content:
            tops = [(t.token, t.logprob) for t in content.content[0].top_logprobs]
            mass = self.map_top_logprobs(tops, labels)
            extra["label_mass"] = sum(mass.values())
            probs = normalise(mass, log_space=False) if sum(mass.values()) > 0 else None
        else:
            probs = None
        if probs is None:
            text = (choice.message.content or "").strip().lower()
            hit = next((lab for lab in labels if text.startswith(lab.lower()[:3])), labels[0])
            probs = {lab: (0.999 if lab == hit else 0.001 / (len(labels) - 1)) for lab in labels}
            extra["no_logprobs"] = True
        return ScoreResult(label_probs=probs, input_tokens=in_tok, output_tokens=1, latency_s=dt, extra=extra)

    def generate(self, prompt: str, max_new_tokens: int = 128) -> GenResult:
        t0 = time.perf_counter()
        resp = self._call(messages=self._messages(prompt), max_tokens=max_new_tokens, temperature=0)
        usage = getattr(resp, "usage", None)
        return GenResult(
            text=resp.choices[0].message.content or "",
            input_tokens=getattr(usage, "prompt_tokens", 0) if usage else 0,
            output_tokens=getattr(usage, "completion_tokens", 0) if usage else 0,
            latency_s=time.perf_counter() - t0,
        )
