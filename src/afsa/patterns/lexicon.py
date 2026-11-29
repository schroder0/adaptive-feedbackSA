"""Small built-in opinion lexicon and cue lists (no downloads needed).

Deliberately compact: the detector only needs to *route* reviews; the LLM does the semantics.
Swap in a larger lexicon (e.g. Hu & Liu opinion lexicon, VADER) by replacing POSITIVE / NEGATIVE.
"""
from __future__ import annotations

POSITIVE = frozenset(["good", "great", "excellent", "amazing", "awesome", "fantastic", "wonderful", "superb", "outstanding", "perfect", "love", "loved", "lovely", "like", "liked", "enjoy", "enjoyed", "enjoyable", "nice", "best", "better", "beautiful", "brilliant", "impressive", "impressed", "happy", "glad", "pleased", "pleasant", "fun", "funny", "delightful", "recommend", "recommended", "worth", "solid", "reliable", "fast", "smooth", "comfortable", "sturdy", "gorgeous", "stunning", "terrific", "fabulous", "favorite", "favourite", "charming", "clever", "fresh", "crisp", "sharp", "bright", "satisfied", "satisfying", "incredible", "remarkable", "masterpiece", "gem", "win", "wins", "winner", "works", "worked", "helpful", "friendly", "elegant", "powerful", "accurate", "affordable", "bargain", "durable", "easy", "fine", "decent", "cool", "joy", "thrilled", "exciting", "excited"])

NEGATIVE = frozenset(["bad", "terrible", "awful", "horrible", "poor", "worst", "worse", "hate", "hated", "dislike", "disappointing", "disappointed", "disappointment", "boring", "dull", "useless", "broken", "broke", "break", "breaks", "waste", "wasted", "junk", "garbage", "trash", "slow", "ugly", "cheap", "flimsy", "annoying", "annoyed", "frustrating", "frustrated", "angry", "sad", "mess", "messy", "fail", "failed", "fails", "failure", "problem", "problems", "issue", "issues", "defective", "faulty", "noisy", "weak", "painful", "pain", "stupid", "ridiculous", "mediocre", "lame", "unreliable", "uncomfortable", "overpriced", "refund", "return", "returned", "crash", "crashed", "crashes", "ruined", "ruin", "ruins", "bug", "buggy", "laggy", "dead", "died", "dies", "stopped", "hard", "difficult", "confusing", "complaint", "regret", "regretted", "sucks", "sucked", "lousy", "pathetic"])

NEGATORS = frozenset(["not", "no", "never", "none", "nothing", "nobody", "neither", "nor", "without", "hardly", "barely", "scarcely", "cannot", "cant", "can't", "isn't", "aren't", "wasn't", "weren't", "don't", "doesn't", "didn't", "won't", "wouldn't", "shouldn't", "couldn't", "haven't", "hasn't", "hadn't", "ain't", "isnt", "arent", "wasnt", "werent", "dont", "doesnt", "didnt", "wont", "wouldnt", "shouldnt", "couldnt", "havent", "hasnt"])

CONTRAST = (
    "but", "however", "although", "though", "even though", "yet", "whereas", "despite", "in spite of",
    "nevertheless", "nonetheless", "on the other hand", "except",
)

INTENSIFIERS = frozenset(["very", "extremely", "really", "so", "too", "incredibly", "absolutely", "totally", "completely", "highly", "super", "quite", "truly", "utterly", "deeply", "fairly", "somewhat", "slightly", "barely", "hardly", "marginally", "kinda", "sorta", "rather", "pretty"])

SARCASM_PHRASES = (
    "yeah right", "oh great", "oh joy", "just what i needed", "just what i wanted", "thanks a lot",
    "thanks for nothing", "what a surprise", "big surprise", "love how", "love that it", "gotta love",
    "so much fun", "real treat", "/s", "as if", "sure, because", "wow, just wow", "brilliant idea",
)

# Negative events that clash with literal praise ("Great! Another update that ruined the app").
NEGATIVE_EVENTS = frozenset(["ruined", "ruin", "broke", "broken", "crashed", "crash", "crashes", "died", "dead", "stopped", "lost", "deleted", "again", "another", "wait", "waited", "waiting", "hours", "late", "delayed", "failed", "fails"])

CONTEXT_CUES = (
    "for the price", "for this price", "for a ", "for its", "considering", "compared to", "than expected",
    "than i expected", "expected", "expectations", "actually", "surprisingly", "only lasted", "for this device",
    "given that", "relative to", "at least", "for what it is",
)
