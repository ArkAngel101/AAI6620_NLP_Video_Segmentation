"""Segmentation baselines (OWNER: Abhishek) + a uniform registry used by the evaluator, the
segmentation->retrieval ablation, the ASR-noise experiment and the ``baseline_index`` stage of scripts/run.py.

All segmenters return sorted segment-start sentence indices beginning with 0, i.e. the same
format as ``segmentation.predict.pick_boundaries``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lecture_navigator.segmentation.baselines.base import Segmenter, normalize_starts
from lecture_navigator.segmentation.baselines.embedding import EmbeddingSimilaritySegmenter
from lecture_navigator.segmentation.baselines.fixed import FixedWindowSegmenter
from lecture_navigator.segmentation.baselines.texttiling import TextTilingSegmenter

_PREDICTORS: dict = {}
_PROB_CACHE: dict = {}
_TRAIN_DEFAULTS = {"left_context": 3, "right_context": 3, "max_length": 256}


def _training_shape(boundary_config, left, right, max_length) -> tuple[int, int, int]:
    """Explicit values win; otherwise the boundary training config; otherwise its defaults."""
    train: dict = {}
    if boundary_config:
        from lecture_navigator.utils.config import PROJECT_ROOT, load_config

        p = Path(boundary_config)
        if (p if p.is_absolute() else PROJECT_ROOT / p).is_file():
            train = load_config(p)
    pick = {k: train.get(k, d) for k, d in _TRAIN_DEFAULTS.items()}
    return (
        int(left if left is not None else pick["left_context"]),
        int(right if right is not None else pick["right_context"]),
        int(max_length if max_length is not None else pick["max_length"]),
    )


class LearnedSegmenter:
    """Adapter: Bijay's fine-tuned boundary classifier behind the Segmenter interface.

    The gap-input shape (``left_context``, ``right_context``, ``max_length``) must match what
    the checkpoint was trained with, so unless passed explicitly it is read from the training
    config (``boundary_config``, default ``configs/boundary.yaml``) rather than hard-coded.
    """

    def __init__(
        self,
        model_dir: str = "outputs/boundary/best",
        threshold: float = 0.5,
        min_len: int = 10,
        local_window: int = 5,
        left_context: int | None = None,
        right_context: int | None = None,
        max_length: int | None = None,
        boundary_config: str | None = "configs/boundary.yaml",
        predictor=None,
    ):
        if predictor is None:
            left_context, right_context, max_length = _training_shape(boundary_config, left_context, right_context, max_length)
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
