"""Dollar-cost estimate from token counts. Prices are config values you fill in from the provider's
current pricing page at experiment time; local models report tokens and latency only."""
from __future__ import annotations


def estimate_cost(input_tokens: float, output_tokens: float, model_cfg: dict) -> float | None:
    pin, pout = model_cfg.get("price_input_per_m"), model_cfg.get("price_output_per_m")
    if pin is None or pout is None:
        return None
    return (input_tokens * pin + output_tokens * pout) / 1e6
