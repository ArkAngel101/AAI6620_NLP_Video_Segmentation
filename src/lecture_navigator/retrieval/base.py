"""Common retriever interface. Every retriever (incl. Abhishek's baselines) implements this
so the evaluation framework can treat them uniformly."""

from __future__ import annotations

from typing import Protocol

from lecture_navigator.schemas import Segment, SearchResult


class Retriever(Protocol):
    name: str

    def index(self, segments: list[Segment]) -> None:
        """(Re)build the index over `segments`."""
        ...

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        ...


def to_results(segments: list[Segment], scores, order) -> list[SearchResult]:
    return [
        SearchResult(rank=r + 1, score=float(scores[i]), segment=segments[i])
        for r, i in enumerate(order)
    ]
