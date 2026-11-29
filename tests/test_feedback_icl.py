from afsa.feedback_icl.core import FeedbackICLBuilder, ICLBuilder, predict_pool, subpools
from afsa.llm.cache import CachedLLM
from afsa.retrieval.embedders import TfidfEmbedder
from afsa.retrieval.retrievers import build_retriever


def _retriever(name, pool):
    emb = None if name in ("random", "bm25") else TfidfEmbedder()
    return build_retriever(name, emb).fit([e.text for e in pool])


def test_pool_prediction_and_subpools(splits, spec, llm):
    recs = predict_pool(splits["pool"], spec, llm, k=4, seed=0)
    assert len(recs) == len(splits["pool"])
    assert all(r["id"] not in r["demo_ids"] for r in recs)  # a target is never its own demo
    pc, pw = subpools(recs)
    assert len(pc) + len(pw) == len(recs) and pw, "mock LLM should make some mistakes"


def test_feedback_prompt_structure(splits, spec, llm):
    recs = predict_pool(splits["pool"], spec, llm, k=4, seed=0)
    for name in ("random", "bm25", "sbert", "mmr", "kmeans"):
        b = FeedbackICLBuilder(spec, recs, _retriever(name, splits["pool"]), k=4)
        prompt, ids = b.build("The battery is not bad but the screen is awful.", seed=0)
        assert len(ids) == 4 and len(set(ids)) == 4
        by_id = {r["id"]: r for r in recs}
        flags = [by_id[i]["correct"] for i in ids]
        assert flags == [False, False, True, True], f"{name}: Pw block must come first, then Pc"
        assert prompt.count("Prediction:") == 4 and prompt.count("Correct Label:") == 5
        assert prompt.count("You are wrong!") == 2 and prompt.count("You are correct!") == 2
        assert prompt.rstrip().endswith("Correct Label:")


def test_icl_prompt_has_no_feedback(splits, spec):
    b = ICLBuilder(spec, splits["pool"], _retriever("kmeans", splits["pool"]), k=4)
    prompt, ids = b.build("great phone", seed=0)
    assert len(ids) == 4 and "Prediction:" not in prompt and prompt.rstrip().endswith("Label:")


def test_cache_hits_and_keeps_latency(tmp_path, llm, spec):
    c = CachedLLM(llm, tmp_path / "c.sqlite")
    a = c.score("Sentence: good\nLabel:", spec.labels)
    b = c.score("Sentence: good\nLabel:", spec.labels)
    assert c.hits == 1 and c.misses == 1 and b.cached and not a.cached
    assert b.label_probs == a.label_probs and b.latency_s == a.latency_s
