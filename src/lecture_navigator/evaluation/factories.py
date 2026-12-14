"""Builders shared by the experiment scripts: segmenters from config (resolving ``auto`` values
from the EDA / tuning outputs) and per-lecture retrievers that share one loaded encoder.

Loading a SentenceTransformer or CrossEncoder per lecture costs seconds and hundreds of MB, so
models are loaded once and each lecture gets a shallow copy with its own index.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

from lecture_navigator.schemas import Segment, Transcript
from lecture_navigator.segmentation.baselines import build_segmenter
from lecture_navigator.segmentation.predict import sentences_to_segments
from lecture_navigator.titling.base import Titler
from lecture_navigator.utils.io import read_json

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------------
# segmenters
# --------------------------------------------------------------------------------------------
def eda_recommendations(cfg: dict) -> dict:
    p = Path(cfg.get("paths", {}).get("eda", ""))
    if p.is_file():
        return read_json(p).get("recommendations") or {}
    return {}


def tuned_params(cfg: dict) -> dict:
    p = Path(cfg.get("paths", {}).get("tuned", ""))
    return read_json(p) if p.is_file() else {}


def resolve_segmenter_params(name: str, cfg: dict, use_tuned: bool = True, overrides: dict | None = None) -> dict[str, Any]:
    """Config params -> constructor kwargs. Precedence: config < tuned (val split) < overrides.
    ``auto`` values come from the train-split EDA; ``use_count_prior`` becomes
    ``mean_segment_len`` (expected segment count prior, also from the train split)."""
    params = dict(cfg["segmentation"]["methods"].get(name, {}))
    rec = eda_recommendations(cfg)
    if use_tuned and name in tuned_params(cfg):
        params.update(tuned_params(cfg)[name]["params"])
    params.update(overrides or {})
    fb = cfg["segmentation"].get("auto_fallback", {"window": 20, "min_len": 5})  # only if the EDA file is missing
    if params.get("window") == "auto":
        params["window"] = int(rec.get("fixed_window_sentences", fb["window"]))
    if params.get("min_len") == "auto":
        params["min_len"] = int(rec.get("min_segment_sentences", fb["min_len"]))
    if params.pop("use_count_prior", False):
        params["mean_segment_len"] = rec.get("mean_segment_len_sentences")
    return params


def make_segmenter(name: str, cfg: dict, use_tuned: bool = True, encoder=None, **override):
    params = resolve_segmenter_params(name, cfg, use_tuned, override)
    if name == "embedding" and encoder is not None:
        params["encoder"] = encoder
        params.pop("model_name", None)
    return build_segmenter(name, **params)


def segment_transcript(seg, t: Transcript) -> list[Segment]:
    times = [(s.start, s.end) for s in t.sentences]
    starts = seg.segment([s.text for s in t.sentences], times)
    return sentences_to_segments(t.lecture_id, t.sentences, starts)


def tfidf_titler(cfg: dict):
    """TF-IDF title baseline with its IDF table fit on YTSeg TRAIN segments (never test)."""
    from lecture_navigator.titling.tfidf import TfidfTitleGenerator

    return TfidfTitleGenerator.from_train(Path(cfg["paths"]["processed"]) / "ytseg_titles_train.jsonl", seed=cfg["seed"],
                                          max_docs=cfg.get("titles", {}).get("tfidf_max_docs", 20000))


def add_titles(segments_by_lecture: dict[str, list[Segment]], mode: str, cfg: dict) -> None:
    if mode in (None, "", "none"):
        return
    gen: Titler
    if mode == "tfidf":
        gen = tfidf_titler(cfg)
    elif mode == "t5":
        from lecture_navigator.titling.generate import TitleGenerator

        gen = TitleGenerator(cfg["titles"]["t5_model_dir"])
    else:
        raise ValueError(f"unknown titles mode {mode!r}")
    for segs in segments_by_lecture.values():
        for s, title in zip(segs, gen.generate([s.text for s in segs])):
            s.title = title


# --------------------------------------------------------------------------------------------
# retrievers
# --------------------------------------------------------------------------------------------
class RetrieverBank:
    """``bank.get(method, lecture_id, segments, transcript)`` -> indexed retriever (cached)."""

    def __init__(self, rcfg: dict, dense_model=None, reranker=None):
        self.rcfg = rcfg
        self._dense_proto = dense_model
        self._reranker = reranker
        self._cache: dict[tuple[str, str, str], object] = {}

    def dense_proto(self):
        if self._dense_proto is None:
            from lecture_navigator.retrieval.dense import DenseRetriever

            self._dense_proto = DenseRetriever(self.rcfg["embedding_model"])
        return self._dense_proto

    def reranker(self):
        if self._reranker is None:
            from lecture_navigator.retrieval.reranker import CrossEncoderReranker

            self._reranker = CrossEncoderReranker(self.rcfg["reranker_model"])
        return self._reranker

    def _new_dense(self):
        d = copy.copy(self.dense_proto())
        d.segments, d.emb = [], None
        return d

    def build(self, method: str):
        from lecture_navigator.retrieval.bm25 import BM25Retriever

        if method == "bm25":
            return BM25Retriever()
        if method == "dense":
            return self._new_dense()
        if method == "dense_rerank":
            from lecture_navigator.retrieval.reranker import DenseRerankRetriever

            return DenseRerankRetriever(self._new_dense(), self.reranker(), self.rcfg.get("recall_k", 20))
        if method in ("hybrid", "hybrid_norerank"):
            from lecture_navigator.retrieval.hybrid import HybridRetriever

            return HybridRetriever(
                [BM25Retriever(), self._new_dense()],
                reranker=self.reranker() if method == "hybrid" else None,
                rrf_k=self.rcfg.get("rrf_k", 60), recall_k=self.rcfg.get("recall_k", 20),
            )
        raise ValueError(f"unknown retriever {method!r}")

    def get(self, method: str, lecture_id: str, segments: list[Segment] | None, transcript: Transcript | None = None, tag: str = ""):
        """``tag`` names the segmentation the index was built on (cache key)."""
        key = (method, lecture_id, tag if method != "keyword" else "")
        if key not in self._cache:
            if method == "keyword":
                from lecture_navigator.retrieval.bm25 import KeywordSearchRetriever

                if transcript is None:
                    raise ValueError("keyword baseline needs the transcript")
                r = KeywordSearchRetriever.from_transcript(transcript)
            else:
                r = self.build(method)
                r.index(segments or [])
            self._cache[key] = r
        return self._cache[key]
