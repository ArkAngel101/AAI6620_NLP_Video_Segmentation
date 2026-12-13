"""Segmentation baselines (OWNER: Abhishek) + a uniform registry used by the evaluator, the
segmentation->retrieval ablation, the ASR-noise experiment and ``build_baseline_index``.

All segmenters return sorted segment-start sentence indices beginning with 0, i.e. the same
format as ``segmentation.predict.pick_boundaries``.
"""

from __future__ import annotations

from typing import Any

from lecture_navigator.segmentation.baselines.base import Segmenter, normalize_starts
from lecture_navigator.segmentation.baselines.embedding import EmbeddingSimilaritySegmenter
from lecture_navigator.segmentation.baselines.fixed import FixedWindowSegmenter
from lecture_navigator.segmentation.baselines.texttiling import TextTilingSegmenter

_PREDICTORS: dict = {}
_PROB_CACHE: dict = {}


class LearnedSegmenter:
    """Adapter: Bijay's fine-tuned boundary classifier behind the Segmenter interface."""

    def __init__(
        self,
        model_dir: str = "outputs/boundary/best",
        threshold: float = 0.5,
        min_len: int = 10,
        local_window: int = 5,
        left_context: int = 3,
        right_context: int = 3,
        max_length: int = 256,
        predictor=None,
    ):
        if predictor is None:
            key = (str(model_dir), left_context, right_context, max_length)
            if key not in _PREDICTORS:  # load the checkpoint once per process (tuning reuses it)
                from lecture_navigator.segmentation.predict import BoundaryPredictor

                _PREDICTORS[key] = BoundaryPredictor(model_dir, left_context, right_context, max_length)
            predictor = _PREDICTORS[key]
        self.predictor = predictor
        self.threshold, self.min_len, self.local_window = threshold, min_len, local_window
        self.name = "learned"

    def probs(self, sentences: list[str]):
        """Boundary probabilities, cached per document so threshold sweeps run the model once."""
        cache = _PROB_CACHE.setdefault(id(self.predictor), {})
        key = hash(tuple(sentences))
        if key not in cache:
            if len(cache) > 5000:
                cache.clear()
            cache[key] = self.predictor.boundary_probs(sentences)
        return cache[key]

    def segment(self, sentences: list[str], times=None) -> list[int]:
        from lecture_navigator.segmentation.predict import pick_boundaries

        if len(sentences) < 2:
            return [0]
        return pick_boundaries(self.probs(sentences), self.threshold, self.min_len, self.local_window)


class OracleSegmenter:
    """Gold boundaries (upper bound for the segmentation->retrieval ablation on YTSeg)."""

    name = "oracle"

    def __init__(self, starts: list[int]):
        self.starts = starts

    def segment(self, sentences, times=None) -> list[int]:
        return normalize_starts(self.starts, len(sentences))


REGISTRY: dict[str, type] = {
    "fixed": FixedWindowSegmenter,
    "texttiling": TextTilingSegmenter,
    "embedding": EmbeddingSimilaritySegmenter,
    "learned": LearnedSegmenter,
}


def build_segmenter(name: str, **params: Any) -> Segmenter:
    """``build_segmenter("texttiling", block_size=6)``; unknown params raise TypeError."""
    try:
        cls = REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown segmenter {name!r}; choose from {sorted(REGISTRY)}") from None
    seg = cls(**params)
    return seg


__all__ = [
    "Segmenter",
    "FixedWindowSegmenter",
    "TextTilingSegmenter",
    "EmbeddingSimilaritySegmenter",
    "LearnedSegmenter",
    "OracleSegmenter",
    "REGISTRY",
    "build_segmenter",
]
