"""End-to-end Lecture Navigator pipeline (Bijay: integration).

Offline (once per lecture):  sentences -> boundary probs -> segments -> titles -> index
Online  (per query):         query -> retriever -> ranked segments with start times
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

from lecture_navigator.retrieval.base import Retriever
from lecture_navigator.schemas import SearchResponse, Segment, Sentence, Transcript
from lecture_navigator.segmentation.predict import (
    BoundaryPredictor,
    pick_boundaries,
    sentences_to_segments,
)
from lecture_navigator.titling.generate import TitleGenerator
from lecture_navigator.utils.config import load_config

METHODS = ("bm25", "dense", "dense_rerank", "hybrid")


class LectureNavigator:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.segments: dict[str, list[Segment]] = {}  # lecture_id -> search units
        self.chapters: dict[str, list[Segment]] = {}  # lecture_id -> coarse chapters for display
        self._boundary: BoundaryPredictor | None = None
        self._titler: TitleGenerator | None = None
        self._dense = None
        self._reranker = None
        self._retrievers: dict[tuple[str, str], Retriever] = {}

    @classmethod
    def from_config(cls, path: str = "configs/pipeline.yaml") -> LectureNavigator:
        return cls(load_config(path))

    # ---- lazily-loaded models -------------------------------------------------------------
    @property
    def boundary(self) -> BoundaryPredictor:
        if self._boundary is None:
            c = self.cfg["segmentation"]
            self._boundary = BoundaryPredictor(
                c["model_dir"], c["left_context"], c["right_context"], c["max_length"]
            )
        return self._boundary

    @property
    def titler(self) -> TitleGenerator:
        if self._titler is None:
            self._titler = TitleGenerator(self.cfg["titling"]["model_dir"])
        return self._titler

    def _get_dense(self):
        if self._dense is None:
            from lecture_navigator.retrieval.dense import DenseRetriever

            self._dense = DenseRetriever(self.cfg["retrieval"]["embedding_model"])
        return self._dense

    def _new_dense(self):
        """Fresh DenseRetriever index that shares the already-loaded encoder (no model reload)."""
        d = copy.copy(self._get_dense())
        d.segments, d.emb = [], None
        return d

    def _get_reranker(self):
        if self._reranker is None:
            from lecture_navigator.retrieval.reranker import CrossEncoderReranker

            self._reranker = CrossEncoderReranker(self.cfg["retrieval"]["reranker_model"])
        return self._reranker

    # ---- offline --------------------------------------------------------------------------
    def process_lecture(self, transcript: Transcript, generate_titles: bool = True) -> list[Segment]:
        sents: list[Sentence] = transcript.sentences
        seg_cfg = self.cfg["segmentation"]
        probs = self.boundary.boundary_probs([s.text for s in sents])
        starts = pick_boundaries(
            probs, seg_cfg["threshold"], seg_cfg["min_segment_sentences"], seg_cfg["local_window"]
        )
        segs = sentences_to_segments(transcript.lecture_id, sents, starts)
        # chapters: same boundary probabilities, coarser operating point (YTSeg-val WindowDiff optimum)
        ch_cfg = seg_cfg.get("chapters")
        chaps = []
        if ch_cfg:
            ch_starts = pick_boundaries(probs, ch_cfg["threshold"], ch_cfg["min_segment_sentences"], ch_cfg["local_window"])
            chaps = sentences_to_segments(transcript.lecture_id, sents, ch_starts)
        if generate_titles:
            both = segs + chaps
            for seg, title in zip(both, self.titler.generate([s.text for s in both])):
                seg.title = title
        self.add_segments(transcript.lecture_id, segs)
        if chaps:
            self.chapters[transcript.lecture_id] = chaps
        return segs

    def add_segments(self, lecture_id: str, segments: list[Segment]) -> None:
        """Register segments directly (used for fixed-window ablation or pre-computed output)."""
        self.segments[lecture_id] = segments
        # drop this lecture's retrievers AND the all-lectures ("*") ones, which now miss it
        self._retrievers = {
            k: v for k, v in self._retrievers.items() if k[1] not in (lecture_id, "*")
        }

    # ---- online ---------------------------------------------------------------------------
    def _build_retriever(self, method: str) -> Retriever:
        rc = self.cfg["retrieval"]
        if method == "dense":
            return self._new_dense()
        if method == "dense_rerank":
            from lecture_navigator.retrieval.reranker import DenseRerankRetriever

            return DenseRerankRetriever(self._new_dense(), self._get_reranker(), rc["recall_k"])
        if method in ("bm25", "hybrid"):
            from lecture_navigator.retrieval.bm25 import BM25Retriever  # Abhishek's baseline

            if method == "bm25":
                return BM25Retriever()
            from lecture_navigator.retrieval.hybrid import HybridRetriever

            return HybridRetriever(
                [BM25Retriever(), self._new_dense()],
                reranker=self._get_reranker() if rc.get("hybrid_rerank", True) else None,
                rrf_k=rc["rrf_k"],
                recall_k=rc["recall_k"],
            )
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")

    def _retriever_for(self, method: str, lecture_id: str | None) -> Retriever:
        key = (method, lecture_id or "*")
        if key not in self._retrievers:
            segs = (
                self.segments[lecture_id]
                if lecture_id
                else [s for ss in self.segments.values() for s in ss]
            )
            r = self._build_retriever(method)
            r.index(segs)
            self._retrievers[key] = r
        return self._retrievers[key]

    def search(
        self, query: str, lecture_id: str | None = None, top_k: int = 5, method: str | None = None
    ) -> SearchResponse:
        method = method or self.cfg["retrieval"]["default_method"]
        if lecture_id is not None and lecture_id not in self.segments:
            raise KeyError(f"lecture {lecture_id!r} has not been indexed")
        t0 = time.perf_counter()
        results = self._retriever_for(method, lecture_id).search(query, top_k)
        return SearchResponse(
            query=query,
            method=method,
            latency_ms=(time.perf_counter() - t0) * 1000,
            results=results,
        )

    # ---- persistence ----------------------------------------------------------------------
    def save_index(self, path: str | Path) -> None:
        data = {lid: [s.model_dump() for s in ss] for lid, ss in self.segments.items()}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data))

    def load_index(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text())
        for lid, ss in data.items():
            self.add_segments(lid, [Segment(**s) for s in ss])

    def save_chapters(self, path: str | Path) -> None:
        data = {lid: [s.model_dump() for s in ss] for lid, ss in self.chapters.items()}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data))

    def load_chapters(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text())
        self.chapters.update({lid: [Segment(**s) for s in ss] for lid, ss in data.items()})
