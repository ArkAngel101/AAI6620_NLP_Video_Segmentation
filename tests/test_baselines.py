import numpy as np
import pytest

from lecture_navigator.retrieval.bm25 import BM25Retriever, KeywordSearchRetriever
from lecture_navigator.segmentation.baselines import (
    EmbeddingSimilaritySegmenter,
    FixedWindowSegmenter,
    LearnedSegmenter,
    TextTilingSegmenter,
    build_segmenter,
)
from lecture_navigator.segmentation.baselines.base import depth_scores, select_boundaries
from lecture_navigator.titling.tfidf import TfidfTitleGenerator
from tests.conftest import make_segments

GOLD = [0, 12, 24, 36]  # conftest.lecture: 4 topics x 12 sentences


def texts(t):
    return [s.text for s in t.sentences]


def test_fixed_window_sentences_and_seconds(lecture):
    assert FixedWindowSegmenter(10).segment(texts(lecture)) == [0, 10, 20, 30, 40]
    times = [(s.start, s.end) for s in lecture.sentences]
    assert FixedWindowSegmenter(seconds=60).segment(texts(lecture), times) == [0, 12, 24, 36]


def test_depth_scores_valley():
    d = depth_scores(np.array([0.9, 0.8, 0.2, 0.7, 0.9]))
    assert d.argmax() == 2 and d[2] == pytest.approx(0.7 + 0.7)


def test_cutoff_keeps_near_equal_peaks():
    """Regression: peaks of almost identical depth must all survive the Hearst cut-off,
    independent of floating-point noise (failed on Apple Silicon with candidate-only stats)."""
    for eps in (0.0, 1e-4, -1e-4, 3e-7):
        s = np.zeros(47)
        s[[11, 23, 35]] = [1.5777 + eps, 1.5777, 1.5777 - eps]
        s[[12, 24, 36]] = 0.6586  # shoulders, not local maxima
        assert select_boundaries(s, 48, min_len=6) == [0, 12, 24, 36]


def test_select_boundaries_min_len_and_count():
    s = np.zeros(29)
    s[[9, 11, 19]] = [1.0, 0.9, 0.8]
    assert select_boundaries(s, 30, n_segments=3, min_len=5) == [0, 10, 20]
    assert select_boundaries(s, 30, threshold=0.85, min_len=1) == [0, 10, 12]


@pytest.mark.parametrize("seg_factory", [
    lambda enc: TextTilingSegmenter(block_size=5, min_len=6),
    lambda enc: EmbeddingSimilaritySegmenter(encoder=enc, window=4, min_len=6),
])
def test_unsupervised_baselines_find_topic_shifts(lecture, encoder, seg_factory):
    starts = seg_factory(encoder).segment(texts(lecture))
    assert starts[0] == 0
    # every true boundary found within +/-2 sentences, no more than one spurious boundary
    for g in GOLD[1:]:
        assert any(abs(g - s) <= 2 for s in starts), (g, starts)
    assert len(starts) <= len(GOLD) + 1


def test_expected_count_prior(lecture, encoder):
    seg = EmbeddingSimilaritySegmenter(encoder=encoder, window=4, min_len=6, mean_segment_len=12)
    assert len(seg.segment(texts(lecture))) == 4


def test_learned_adapter_with_fake_predictor():
    class Fake:
        def boundary_probs(self, sents):
            p = np.zeros(len(sents))
            p[0], p[15] = 1.0, 0.95
            return p
    seg = LearnedSegmenter(predictor=Fake(), threshold=0.5, min_len=5)
    assert seg.segment(["x"] * 30) == [0, 15]


def test_registry():
    assert build_segmenter("fixed", window=7).segment(["a"] * 15) == [0, 7, 14]
    with pytest.raises(ValueError):
        build_segmenter("nope")


def test_bm25_ranks_topical_segment_first(lecture):
    segs = make_segments(lecture, GOLD)
    r = BM25Retriever()
    r.index(segs)
    res = r.search("how are eigenvectors of a matrix computed", top_k=4)
    assert res[0].segment.sent_start == 24
    # 1-based consecutive ranks; segments sharing no query term are not returned (no padding)
    assert [x.rank for x in res] == list(range(1, len(res) + 1))
    assert BM25Retriever().search("anything") == []  # empty index is not an error


def test_bm25_works_inside_bijays_hybrid(lecture):
    from lecture_navigator.retrieval.hybrid import HybridRetriever
    segs = make_segments(lecture, GOLD)
    h = HybridRetriever([BM25Retriever(), BM25Retriever(use_title=False)], reranker=None, recall_k=4)
    h.index(segs)
    assert h.search("bayes posterior", top_k=1)[0].segment.sent_start == 36


def test_keyword_search_baseline(lecture):
    kw = KeywordSearchRetriever.from_transcript(lecture)
    res = kw.search("posterior probability", top_k=3)
    assert res and all(36 <= r.segment.sent_start < 48 for r in res)
    assert res[0].segment.sent_end - res[0].segment.sent_start == 1  # sentence-level timestamps
    assert kw.search("completely unrelated words zebra") == []


def test_tfidf_titles(lecture):
    segs = make_segments(lecture, GOLD)
    titles = TfidfTitleGenerator(n_terms=2).generate([s.text for s in segs])
    assert len(titles) == 4 and all(titles)
    assert any(w in titles[2].lower() for w in ["eigen", "matrix", "diagonal", "basis", "linear"])
    assert TfidfTitleGenerator().generate([]) == []


@pytest.mark.parametrize("smoothing", [1, 2, 3])
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_texttiling_short_documents_do_not_crash(n, smoothing):
    # regression: np.convolve(mode="same") returned more values than gaps for short documents
    starts = TextTilingSegmenter(smoothing=smoothing).segment([f"word{i} alpha beta gamma" for i in range(n)])
    assert starts[0] == 0 and starts == sorted(set(starts)) and all(0 <= s < max(n, 1) for s in starts)


def test_smooth_keeps_length():
    from lecture_navigator.segmentation.baselines.base import smooth

    for n in range(1, 8):
        assert smooth(np.arange(n, dtype=float), 3).shape == (n,)


def test_select_boundaries_one_segment_means_no_boundary():
    scores = np.array([0, 1, 0, 0, 0, 0, 0, 0, 0, 2, 0], dtype=float)
    assert select_boundaries(scores, 12, n_segments=1) == [0]
    assert select_boundaries(scores, 12, n_segments=2) == [0, 10]


def test_learned_adapter_reads_context_from_training_config(tmp_path):
    import lecture_navigator.segmentation.baselines as B

    cfg = tmp_path / "boundary.yaml"
    cfg.write_text("left_context: 5\nright_context: 2\nmax_length: 128\n")
    assert B._training_shape(str(cfg), None, None, None) == (5, 2, 128)
    assert B._training_shape(str(cfg), 1, None, 64) == (1, 2, 64)          # explicit wins
    assert B._training_shape(str(tmp_path / "missing.yaml"), None, None, None) == (3, 3, 256)


def test_bm25_returns_matching_segments_even_with_zero_score():
    # a term in exactly half the segments has IDF 0 -> score 0, but the segment still matches
    from lecture_navigator.schemas import Segment

    def seg(i, t):
        return Segment(segment_id=str(i), lecture_id="L", start=10.0 * i, end=10.0 * i + 9, sent_start=i, sent_end=i + 1, text=t)

    r = BM25Retriever()
    r.index([seg(0, "alpha one"), seg(1, "alpha two"), seg(2, "beta three"), seg(3, "gamma four")])
    assert [x.segment.segment_id for x in r.search("alpha", 4)] == ["0", "1"]
    assert r.search("zebra", 4) == []


def test_sentence_encoder_loads_model_once_and_caches_documents(monkeypatch):
    import sys
    import types

    from lecture_navigator.segmentation.baselines import embedding as emb

    calls = {"load": 0, "encode": 0}

    class FakeST:
        def __init__(self, name, device=None):
            calls["load"] += 1

        def encode(self, texts, **kw):
            calls["encode"] += 1
            return np.ones((len(texts), 4), dtype=np.float32)

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeST))
    monkeypatch.setattr(emb, "_MODELS", {})
    monkeypatch.setattr(emb, "_EMBEDDINGS", emb.OrderedDict())
    a, b = emb.SentenceTransformerEncoder("fake"), emb.SentenceTransformerEncoder("fake", cache_docs=1)
    for enc, texts in [(a, ["x", "y"]), (b, ["x", "y"]), (b, ["z"]), (a, ["x", "y"])]:
        enc(texts)
    assert calls == {"load": 1, "encode": 3}  # one load; ["x","y"] cached once, then evicted by ["z"] (cache_docs=1)
