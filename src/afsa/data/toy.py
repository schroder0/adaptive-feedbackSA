"""Synthetic review generator for offline smoke tests (never for reported results).

Produces 3-class reviews containing the linguistic phenomena the project targets
(negation, contrast, mixed aspects, sarcasm, context) so the whole pipeline can be exercised
without downloads or a GPU.
"""
from __future__ import annotations

import random

from ..types import Example

ITEMS = ["phone", "camera", "laptop", "headphones", "blender", "router", "watch", "speaker", "kettle", "tablet"]
ASPECTS = ["battery", "screen", "sound", "design", "price", "build quality", "delivery", "software", "keyboard"]
POS = ["great", "excellent", "amazing", "fantastic", "solid", "impressive", "reliable", "lovely"]
NEG = ["terrible", "awful", "disappointing", "useless", "flimsy", "poor", "annoying", "horrible"]


def _templates(rng: random.Random) -> tuple[str, str]:
    item, a1, a2 = rng.choice(ITEMS), *rng.sample(ASPECTS, 2)
    p, n = rng.choice(POS), rng.choice(NEG)
    kind = rng.random()
    if kind < 0.22:
        return f"The {item} is {p}. The {a1} is {rng.choice(POS)} too.", "positive"
    if kind < 0.40:
        return f"The {item} is {n} and the {a1} is {rng.choice(NEG)}.", "negative"
    if kind < 0.50:  # negation of negative -> mildly positive
        return f"The {a1} is not {n} at all, I would buy this {item} again.", "positive"
    if kind < 0.58:  # negation of positive -> negative
        return f"Honestly the {item} is not {p}, and I would not recommend it.", "negative"
    if kind < 0.68:  # contrast with dominant second clause
        if rng.random() < 0.5:
            return f"The {a1} is {p}, but the {a2} is so {n} that I returned the {item}.", "negative"
        return f"The {a1} is a bit {n}, but overall the {item} is {p} and I love it.", "positive"
    if kind < 0.80:  # mixed / neutral
        return f"The {a1} is {p} while the {a2} is {n}; it is an okay {item}.", "neutral"
    if kind < 0.87:  # plain neutral
        return f"I bought the {item} last week. It arrived on Tuesday and has a {a1}.", "neutral"
    if kind < 0.94:  # sarcasm
        return f"Oh great, another {item} whose {a1} crashed again after two days. Just what I needed!", "negative"
    # context
    return f"The {a1} only lasted 4 hours, which is actually impressive for this {item}.", "positive"


def generate(n_train: int, n_test: int, seed: int = 0) -> tuple[list[Example], list[Example]]:
    rng = random.Random(seed)

    def make(n: int, prefix: str) -> list[Example]:
        out, seen = [], set()
        while len(out) < n:
            text, label = _templates(rng)
            text = f"{text} (#{prefix}{len(out)})"  # keep texts unique so leak checks are meaningful
            if text in seen:
                continue
            seen.add(text)
            out.append(Example(id=f"{prefix}{len(out)}", text=text, label=label))
        return out

    return make(n_train, "tr"), make(n_test, "te")
