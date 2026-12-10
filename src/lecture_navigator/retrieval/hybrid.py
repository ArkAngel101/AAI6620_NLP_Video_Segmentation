"""Hybrid ranking: Reciprocal Rank Fusion of any set of retrievers (e.g. BM25 + dense),
optionally followed by a cross-encoder rerank.

The BM25 retriever itself is Abhishek's baseline (lecture_navigator/retrieval/bm25.py); it just
has to satisfy the `Retriever` protocol in base.py.
"""

from __future__ import annotations

from collections import defaultdict

from lecture_navigator.retrieval.base import Retriever
from lecture_navigator.retrieval.reranker import CrossEncoderReranker
from lecture_navigator.schemas import Segment, SearchResult


class HybridRetriever:
    name = "hybrid"

    def __init__(
        self,
        retrievers: list[Retriever],
        reranker: CrossEncoderReranker | None = None,
        rrf_k: int = 60,
        recall_k: int = 20,
        weights: list[float] | None = None,
    ):
        self.retrievers = retrievers
        self.reranker = reranker
        self.rrf_k, self.recall_k = rrf_k, recall_k
        self.weights = weights or [1.0] * len(retrievers)

    def index(self, segments: list[Segment]) -> None:
        for r in self.retrievers:
            r.index(segments)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        fused: dict[str, float] = defaultdict(float)
        by_id: dict[str, Segment] = {}
        for w, r in zip(self.weights, self.retrievers):
            for res in r.search(query, top_k=max(self.recall_k, top_k)):
                fused[res.segment.segment_id] += w / (self.rrf_k + res.rank)
                by_id[res.segment.segment_id] = res.segment
        ranked = sorted(fused.items(), key=lambda kv: -kv[1])[: max(self.recall_k, top_k)]
        results = [
            SearchResult(rank=i + 1, score=s, segment=by_id[sid]) for i, (sid, s) in enumerate(ranked)
        ]
        if self.reranker is not None:
            return self.reranker.rerank(query, results, top_k)
        return results[:top_k]
