"""Two-stage retrieval: dense recall (top `recall_k`), then cross-encoder rerank for precision."""

from __future__ import annotations

from lecture_navigator.retrieval.dense import DenseRetriever
from lecture_navigator.schemas import Segment, SearchResult


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device=None):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device)

    def rerank(self, query: str, results: list[SearchResult], top_k: int) -> list[SearchResult]:
        if not results:
            return []
        scores = self.model.predict([(query, r.segment.text) for r in results])
        ranked = sorted(zip(results, scores), key=lambda x: -x[1])[:top_k]
        return [
            SearchResult(rank=i + 1, score=float(sc), segment=r.segment)
            for i, (r, sc) in enumerate(ranked)
        ]


class DenseRerankRetriever:
    name = "dense_rerank"

    def __init__(self, dense: DenseRetriever, reranker: CrossEncoderReranker, recall_k: int = 20):
        self.dense, self.reranker, self.recall_k = dense, reranker, recall_k

    def index(self, segments: list[Segment]) -> None:
        self.dense.index(segments)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        cands = self.dense.search(query, top_k=max(self.recall_k, top_k))
        return self.reranker.rerank(query, cands, top_k)
