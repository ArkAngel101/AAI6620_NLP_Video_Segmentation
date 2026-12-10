"""OWNER: Abhishek -- BM25 segment-level baseline (and raw transcript keyword search baseline).

Must satisfy the `Retriever` protocol (retrieval/base.py). Bijay's HybridRetriever and
pipeline import `BM25Retriever` from here.
"""

from __future__ import annotations

from lecture_navigator.schemas import Segment, SearchResult


class BM25Retriever:
    name = "bm25"

    def index(self, segments: list[Segment]) -> None:
        raise NotImplementedError("Abhishek: implement with rank_bm25.BM25Okapi")

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        raise NotImplementedError("Abhishek: implement")
