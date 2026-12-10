"""Shared data contracts between Bijay's modelling code and Abhishek's data/eval code.

Change these only after agreeing with your teammate -- both sides depend on them.
See docs/interfaces.md for the on-disk (JSONL) versions.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Sentence(BaseModel):
    """One ASR sentence with timing (seconds from the start of the video)."""

    text: str
    start: float
    end: float


class Segment(BaseModel):
    """A topic segment of a lecture: contiguous sentences [sent_start, sent_end)."""

    segment_id: str
    lecture_id: str
    start: float
    end: float
    sent_start: int
    sent_end: int
    text: str
    title: str = ""


class SearchResult(BaseModel):
    rank: int
    score: float
    segment: Segment


class Transcript(BaseModel):
    lecture_id: str
    sentences: list[Sentence]
    video_url: str | None = None


class SearchRequest(BaseModel):
    query: str
    lecture_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=50)
    method: str | None = None  # bm25 | dense | dense_rerank | hybrid (default from config)


class SearchResponse(BaseModel):
    query: str
    method: str
    latency_ms: float
    results: list[SearchResult]
