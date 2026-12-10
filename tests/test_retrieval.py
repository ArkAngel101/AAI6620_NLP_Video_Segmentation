from lecture_navigator.retrieval.base import to_results
from lecture_navigator.retrieval.hybrid import HybridRetriever
from lecture_navigator.schemas import Segment


def seg(i):
    return Segment(
        segment_id=f"L:{i}", lecture_id="L", start=i * 60.0, end=i * 60.0 + 59,
        sent_start=i, sent_end=i + 1, text=f"text {i}",
    )


class FakeRetriever:
    def __init__(self, order):
        self.order, self.segs = order, []

    def index(self, segments):
        self.segs = segments

    def search(self, query, top_k=5):
        return to_results(self.segs, [1.0] * len(self.segs), self.order[:top_k])


def test_rrf_fuses_rankings():
    segs = [seg(i) for i in range(4)]
    a, b = FakeRetriever([0, 1, 2, 3]), FakeRetriever([1, 0, 3, 2])
    h = HybridRetriever([a, b], reranker=None, recall_k=4)
    h.index(segs)
    top = h.search("q", top_k=2)
    assert {r.segment.segment_id for r in top} == {"L:0", "L:1"}  # both rank 1/2 in each list
    assert [r.rank for r in top] == [1, 2]
