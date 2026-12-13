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
    assert [x.rank for x in res] == [1, 2, 3, 4]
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
