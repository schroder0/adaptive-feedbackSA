"""Local Hugging Face backend with label-constrained scoring.

`first_token` (the paper's choice): one forward pass; each label's score is the log-sum-exp of the
next-token log-probs over its first sub-token variants ("positive", "Positive", with/without space).
Tokens shared by two labels are removed so the label sets are disjoint.

`full_sequence`: sum of log-probs over the full label token sequence (robust when first sub-tokens
collide, e.g. "optimism"/"optimistic"); costs one sequence per label.
"""
from __future__ import annotations

import logging
import math
import time

from ..types import ScoreResult
from .base import LLM, GenResult, normalise

log = logging.getLogger(__name__)

DEFAULT_SYSTEM = "You are a careful sentiment analysis assistant. Answer with exactly one label and nothing else."


class HFLocalLLM(LLM):
    def __init__(
        self,
        model_name: str,
        load_in_4bit: bool = True,
        use_chat_template: bool = True,
        scoring: str = "first_token",
        max_input_tokens: int = 4096,
        system_prompt: str | None = DEFAULT_SYSTEM,
        dtype: str = "float16",
        device_map: str = "auto",
        **_: object,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_id = model_name
        self.use_chat = use_chat_template
        self.scoring = scoring
        self.max_input_tokens = max_input_tokens
        self.system_prompt = system_prompt
        self.load_in_4bit = load_in_4bit

        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kwargs: dict = {"device_map": device_map, "torch_dtype": getattr(torch, dtype)}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=getattr(torch, dtype), bnb_4bit_quant_type="nf4"
            )
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        self.model.eval()
        self._label_tokens: dict[tuple, dict[str, list[int]]] = {}

    def signature(self) -> dict:
        return {
            "model_id": self.model_id,
            "chat": self.use_chat,
            "scoring": self.scoring,
            "4bit": self.load_in_4bit,
            "system": self.system_prompt,
        }

    # ---------- formatting ----------
    def _format(self, prompt: str) -> tuple[str, str, bool]:
        """Return (text, label prefix, add_special_tokens)."""
        if self.use_chat:
            msgs = []
            if self.system_prompt:
                msgs.append({"role": "system", "content": self.system_prompt})
            msgs.append({"role": "user", "content": prompt})
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            return text, "", False  # template already contains BOS
        return prompt, " ", True

    def _first_tokens(self, labels: list[str], prefix: str) -> dict[str, list[int]]:
        key = (tuple(labels), prefix)
        if key in self._label_tokens:
            return self._label_tokens[key]
        cand: dict[str, set[int]] = {}
        for lab in labels:
            ids = set()
            for v in {lab, lab.lower(), lab.capitalize(), lab.upper()}:
                for p in {prefix, "", " "}:
                    enc = self.tok.encode(p + v, add_special_tokens=False)
                    if enc:
                        ids.add(enc[0])
            cand[lab] = ids
        shared = set()
        for a in labels:
            for b in labels:
                if a < b:
                    shared |= cand[a] & cand[b]
        result = {lab: sorted(cand[lab] - shared) for lab in labels}
        empty = [lab for lab, ids in result.items() if not ids]
        if empty:
            raise ValueError(
                f"labels {empty} share all first sub-tokens with another label; use scoring: full_sequence"
            )
        self._label_tokens[key] = result
        return result

    # ---------- scoring ----------
    def score_batch(self, prompts: list[str], labels: list[str]) -> list[ScoreResult]:
        if self.scoring == "full_sequence":
            return [self._score_full(p, labels) for p in prompts]
        torch = self.torch
        formatted = [self._format(p) for p in prompts]
        texts = [f[0] for f in formatted]
        prefix, add_special = formatted[0][1], formatted[0][2]
        self.tok.padding_side = "left"
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=add_special)
        n_tokens = enc["attention_mask"].sum(dim=1).tolist()
        if max(n_tokens) > self.max_input_tokens:
            log.warning("prompt of %d tokens exceeds max_input_tokens=%d", max(n_tokens), self.max_input_tokens)
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        # left padding: give real tokens positions 0..n-1 so padded and unpadded prompts score identically
        enc["position_ids"] = (enc["attention_mask"].long().cumsum(-1) - 1).clamp(min=0)
        label_ids = self._first_tokens(labels, prefix)
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(**enc).logits[:, -1, :].float()
        logp = torch.log_softmax(logits, dim=-1).cpu()
        dt = (time.perf_counter() - t0) / len(prompts)
        out = []
        for i in range(len(prompts)):
            scores = {lab: torch.logsumexp(logp[i, ids], dim=0).item() for lab, ids in label_ids.items()}
            mass = sum(math.exp(s) for s in scores.values())
            out.append(
                ScoreResult(
                    label_probs=normalise(scores),
                    input_tokens=int(n_tokens[i]),
                    output_tokens=1,
                    latency_s=dt,
                    extra={"label_mass": mass},
                )
            )
        return out

    def score(self, prompt: str, labels: list[str]) -> ScoreResult:
        return self.score_batch([prompt], labels)[0]

    def _score_full(self, prompt: str, labels: list[str]) -> ScoreResult:
        torch = self.torch
        text, prefix, add_special = self._format(prompt)
        p_ids = self.tok.encode(text, add_special_tokens=add_special)
        seqs, spans = [], []
        for lab in labels:
            l_ids = self.tok.encode(prefix + lab, add_special_tokens=False)
            seqs.append(p_ids + l_ids)
            spans.append((len(p_ids), len(p_ids) + len(l_ids)))
        width = max(len(s) for s in seqs)
        pad = self.tok.pad_token_id
        ids = torch.tensor([s + [pad] * (width - len(s)) for s in seqs], device=self.model.device)
        mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=self.model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            logp = torch.log_softmax(self.model(input_ids=ids, attention_mask=mask).logits.float(), dim=-1)
        scores = {}
        for j, lab in enumerate(labels):
            a, b = spans[j]
            scores[lab] = sum(logp[j, t - 1, seqs[j][t]].item() for t in range(a, b))
        return ScoreResult(
            label_probs=normalise(scores),
            input_tokens=len(p_ids),
            output_tokens=1,
            latency_s=time.perf_counter() - t0,
        )

    def generate(self, prompt: str, max_new_tokens: int = 128) -> GenResult:
        torch = self.torch
        text, _, add_special = self._format(prompt)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=add_special).to(self.model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        new = out[0, enc["input_ids"].shape[1]:]
        return GenResult(
            text=self.tok.decode(new, skip_special_tokens=True),
            input_tokens=int(enc["input_ids"].shape[1]),
            output_tokens=int(new.shape[0]),
            latency_s=time.perf_counter() - t0,
        )
