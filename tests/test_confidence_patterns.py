import numpy as np
import pytest

from afsa.confidence.core import TemperatureScaler, features, parse_verbalized
from afsa.llm.openai_compat import OpenAICompatLLM
from afsa.patterns.rules import detect, select_routes


def test_features():
    f = features({"a": 0.7, "b": 0.2, "c": 0.1})
    assert f["conf"] == pytest.approx(0.7) and f["margin"] == pytest.approx(0.5) and 0 < f["entropy"] < 1


def test_temperature_scaling_fixes_overconfidence():
    rng = np.random.default_rng(0)
    n, k = 2000, 3
    y = rng.integers(0, k, n)
    logits = rng.normal(0, 1, (n, k))
    logits[np.arange(n), y] += 1.0
    P = np.exp(logits * 4)  # sharpen -> overconfident
    P /= P.sum(1, keepdims=True)
    sc = TemperatureScaler().fit(P, y)
    assert sc.T > 2
    Pc = sc.transform(P)
    assert (Pc.argmax(1) == P.argmax(1)).all()  # accuracy unchanged

    def nll(Q):
        return -np.log(Q[np.arange(n), y]).mean()

    assert nll(Pc) < nll(P)


@pytest.mark.parametrize("text,expected", [
    ("The movie was not bad at all.", "negation"),
    ("The camera is excellent, but the battery is terrible.", "contrast"),
    ("The camera is excellent, but the battery is terrible.", "mixed"),
    ("Great! Another update that completely ruined the app.", "sarcasm"),
    ("Oh great, it crashed again. Just what I needed.", "sarcasm"),
    ("The battery lasted only 4 hours, which is actually impressive for this device.", "context"),
    ("It is barely acceptable.", "intensifier"),
])
def test_detector_positive(text, expected):
    assert expected in detect(text).patterns


def test_detector_plain_review_is_clean():
    assert detect("I love this phone, the screen is great.").patterns == []


def test_route_selection_priority_and_fallback():
    assert select_routes(["negation", "contrast", "sarcasm"], max_routes=2) == ["sarcasm", "contrast"]
    assert select_routes(["negation"], active=["contrast"]) == ["other"]
    assert select_routes([]) == ["other"]


def test_verbalized_parse():
    assert parse_verbalized('Sure: {"label": "Positive", "confidence": 85}', ["negative", "positive"]) == ("positive", 0.85)
    assert parse_verbalized("no json", ["a"]) == (None, None)


def test_openai_logprob_mapping():
    m = OpenAICompatLLM.map_top_logprobs([("pos", np.log(0.6)), (" Negative", np.log(0.3)), ("x", 0.0)],
                                         ["negative", "neutral", "positive"])
    assert m["positive"] == pytest.approx(0.6) and m["negative"] == pytest.approx(0.3) and m["neutral"] == 0
