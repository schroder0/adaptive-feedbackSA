"""Build an LLM (wrapped in the persistent cache) from the `model:` block of an experiment config."""
from __future__ import annotations

from .base import LLM
from .cache import CachedLLM


def build_llm(model_cfg: dict, use_cache: bool = True) -> LLM:
    cfg = dict(model_cfg)
    backend = cfg.pop("backend")
    cache_path = cfg.pop("cache_path", "cache/llm_cache.sqlite")
    for k in ("batch_size", "price_input_per_m", "price_output_per_m"):
        cfg.pop(k, None)
    if backend == "hf_local":
        from .hf_local import HFLocalLLM

        llm: LLM = HFLocalLLM(**cfg)
    elif backend == "openai_compat":
        from .openai_compat import OpenAICompatLLM

        llm = OpenAICompatLLM(**cfg)
    elif backend == "mock":
        from .mock import MockLLM

        llm = MockLLM(**cfg)
    else:
        raise ValueError(f"unknown backend {backend!r}")
    return CachedLLM(llm, cache_path) if use_cache else llm
