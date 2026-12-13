"""Embedding-similarity dips (Sentence-BERT; Reimers & Gurevych, 2019).

Sentence embeddings are averaged over a window on each side of every gap; a boundary goes where
the cosine similarity between the two windows dips (scored with TextTiling depth scores, so the
two unsupervised baselines differ ONLY in the representation: bag-of-words vs. SBERT).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from lecture_navigator.segmentation.baselines.base import (
    depth_scores,
    expected_segments,
    select_boundaries,
    smooth,
)

Encoder = Callable[[list[str]], np.ndarray]


class SentenceTransformerEncoder:
    """Lazy wrapper so importing this module never downloads a model."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str | None = None, batch_size: int = 64):
        self.model_name, self.device, self.batch_size = model_name, device, batch_size
        self._model: Any = None

    def __call__(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )


class EmbeddingSimilaritySegmenter:
    def __init__(
        self,
        encoder: Encoder | None = None,
        window: int = 3,
        smoothing: int = 1,
        cutoff: str = "hc",
        threshold: float | None = None,
        min_len: int = 5,
        mean_segment_len: float | None = None,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.encoder = encoder or SentenceTransformerEncoder(model_name)
        self.window, self.smoothing = window, smoothing
        self.cutoff, self.threshold, self.min_len = cutoff, threshold, min_len
        self.mean_segment_len = mean_segment_len
        self.name = "embedding"
        self._cache: dict[int, np.ndarray] = {}

    def embed(self, sentences: list[str]) -> np.ndarray:
        key = hash(tuple(sentences))
        if key not in self._cache:
            e = np.asarray(self.encoder(sentences), dtype=np.float32)
            e /= np.linalg.norm(e, axis=1, keepdims=True).clip(min=1e-12)
            if len(self._cache) > 256:
                self._cache.clear()
            self._cache[key] = e
        return self._cache[key]

    def similarities(self, sentences: list[str]) -> np.ndarray:
        e = self.embed(sentences)
        n, w = len(sentences), self.window
        csum = np.vstack([np.zeros((1, e.shape[1]), dtype=e.dtype), np.cumsum(e, axis=0)])
        sims = np.zeros(max(0, n - 1))
        for g in range(1, n):
            lo, hi = max(0, g - w), min(n, g + w)
            left = (csum[g] - csum[lo]) / (g - lo)
            right = (csum[hi] - csum[g]) / (hi - g)
            den = np.linalg.norm(left) * np.linalg.norm(right)
            sims[g - 1] = float(left @ right / den) if den > 0 else 0.0
        return sims

    def gap_scores(self, sentences: list[str]) -> np.ndarray:
        return depth_scores(smooth(self.similarities(sentences), self.smoothing))

    def segment(self, sentences: list[str], times=None) -> list[int]:
        n = len(sentences)
        if n < 2:
            return [0]
        return select_boundaries(
            self.gap_scores(sentences),
            n,
            threshold=self.threshold,
            cutoff=self.cutoff,
            n_segments=expected_segments(n, self.mean_segment_len),
            min_len=self.min_len,
        )
