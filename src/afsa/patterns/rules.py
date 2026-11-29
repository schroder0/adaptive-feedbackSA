"""Rule-based error-pattern detector and route selection.

The detector only *routes* uncertain reviews to a refinement instruction; it never decides the label.
It must itself be evaluated (Phase 5: precision/recall on ~200 hand-tagged reviews, see
`afsa.eval.detector`). Optional spaCy dependency scope for negation (A8).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .lexicon import (
    CONTEXT_CUES,
    CONTRAST,
    INTENSIFIERS,
    NEGATIVE,
    NEGATIVE_EVENTS,
    NEGATORS,
    POSITIVE,
    SARCASM_PHRASES,
)

PATTERNS = ["negation", "contrast", "mixed", "sarcasm", "context", "intensifier"]
# When several patterns fire, the most "meaning-changing" ones get the refinement instruction first.
PRIORITY = ["sarcasm", "mixed", "contrast", "negation", "context", "intensifier"]

_WORD = re.compile(r"[a-z']+")
_CONTRAST_RE = re.compile(r"\b(" + "|".join(re.escape(c) for c in sorted(CONTRAST, key=len, reverse=True)) + r")\b")
_CLAUSE_SPLIT = re.compile(r"[.;!?]+|\b(?:" + "|".join(re.escape(c) for c in CONTRAST) + r")\b")


@dataclass
class PatternResult:
    patterns: list[str]
    evidence: dict[str, list[str]] = field(default_factory=dict)

    def has(self, p: str) -> bool:
        return p in self.patterns


def _polarity(words: list[str]) -> float:
    s = 0.0
    for i, w in enumerate(words):
        pol = 1.0 if w in POSITIVE else -1.0 if w in NEGATIVE else 0.0
        if pol and any(x in NEGATORS for x in words[max(0, i - 3):i]):
            pol = -pol
        s += pol
    return s


def _negation_spacy(text: str) -> list[str]:
    import spacy

    nlp = _negation_spacy.__dict__.setdefault("nlp", spacy.load("en_core_web_sm"))
    hits = []
    for tok in nlp(text):
        if tok.dep_ == "neg":
            head = tok.head
            scope = [head] + list(head.children)
            if any(t.lower_ in POSITIVE or t.lower_ in NEGATIVE for t in scope):
                hits.append(f"{tok.text} {head.text}")
    return hits


def detect(text: str, use_spacy: bool = False) -> PatternResult:
    low = text.lower()
    words = _WORD.findall(low)
    ev: dict[str, list[str]] = {}

    # negation scoped to an opinion word within 3 tokens (high precision), or spaCy dependency scope
    if use_spacy:
        neg = _negation_spacy(text)
    else:
        neg = [f"{words[j]} .. {w}" for i, w in enumerate(words) if w in POSITIVE or w in NEGATIVE
               for j in range(max(0, i - 3), i) if words[j] in NEGATORS]
        if any(w in NEGATORS for w in words) and any(w in {"recommend", "worth", "buy"} for w in words):
            neg.append("negated recommendation")
    if neg:
        ev["negation"] = neg

    con = [m.group(1) for m in _CONTRAST_RE.finditer(low)]
    if con:
        ev["contrast"] = con

    clauses = [c for c in _CLAUSE_SPLIT.split(low) if c and c.strip()]
    pols = [_polarity(_WORD.findall(c)) for c in clauses]
    if any(p > 0 for p in pols) and any(p < 0 for p in pols):
        ev["mixed"] = [f"clause polarities {pols}"]

    sar = [p for p in SARCASM_PHRASES if p in low]
    has_pos = any(w in POSITIVE for w in words)
    has_event = any(w in NEGATIVE_EVENTS for w in words)
    if has_pos and has_event and ("!" in text or "another" in words or "again" in words):
        sar.append("praise + bad outcome")
    if sar:
        ev["sarcasm"] = sar

    ctx = [c.strip() for c in CONTEXT_CUES if c in low]
    if ctx:
        ev["context"] = ctx

    ints = [w for w in words if w in INTENSIFIERS]
    if ints:
        ev["intensifier"] = ints

    return PatternResult(patterns=[p for p in PATTERNS if p in ev], evidence=ev)


def select_routes(patterns: list[str], active: list[str] | None = None, max_routes: int = 2) -> list[str]:
    """Patterns -> refinement routes. Inactive patterns (A4) fall through to the generic 'other' route."""
    allowed = set(PATTERNS if active is None else active)
    chosen = [p for p in PRIORITY if p in patterns and p in allowed][:max_routes]
    return chosen or ["other"]
