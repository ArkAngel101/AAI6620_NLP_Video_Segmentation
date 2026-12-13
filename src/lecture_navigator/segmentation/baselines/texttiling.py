"""TextTiling (Hearst, 1997) adapted to ASR sentence streams.

Why not ``nltk.TextTilingTokenizer``: it snaps boundaries to *paragraph breaks* (blank lines),
which ASR transcripts do not have, so on Whisper output it returns a single segment or raises.
This implementation keeps Hearst's algorithm -- block comparison of term-frequency vectors,
smoothing, depth scores, mean/sd cut-off -- but uses sentences as the token-sequence unit and
places boundaries directly between sentences.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from lecture_navigator.segmentation.baselines.base import (
    depth_scores,
    expected_segments,
    select_boundaries,
    smooth,
)
from lecture_navigator.utils.text import tokenize


def _cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = sum(v * v for v in a.values()) ** 0.5
    nb = sum(v * v for v in b.values()) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


class TextTilingSegmenter:
    """Parameters
    ----------
    block_size:  sentences per comparison block on each side of a gap (Hearst's k).
    smoothing:   half-width of the moving average over the similarity curve.
    cutoff:      "hc" (mean - sd/2) or "lc" (mean - sd) on depth scores.
    min_len:     minimum segment length in sentences.
    mean_segment_len: if set, select exactly round(n / mean_segment_len) segments instead of a
                 cut-off (an "expected count" prior estimated on the train split).
    """

    def __init__(
        self,
        block_size: int = 6,
        smoothing: int = 1,
        cutoff: str = "hc",
        min_len: int = 5,
        mean_segment_len: float | None = None,
    ):
        self.block_size, self.smoothing = block_size, smoothing
        self.cutoff, self.min_len, self.mean_segment_len = cutoff, min_len, mean_segment_len
        self.name = "texttiling"

    def gap_scores(self, sentences: list[str]) -> np.ndarray:
        """Depth score for each of the n-1 gaps."""
        bags = [Counter(tokenize(s)) for s in sentences]
        n, k = len(bags), self.block_size
        sims = np.zeros(max(0, n - 1))
        for g in range(1, n):
            left: Counter[str] = Counter()
            right: Counter[str] = Counter()
            for b in bags[max(0, g - k) : g]:
                left.update(b)
            for b in bags[g : g + k]:
                right.update(b)
            sims[g - 1] = _cosine(left, right)
        return depth_scores(smooth(sims, self.smoothing))

    def segment(self, sentences: list[str], times=None) -> list[int]:
        n = len(sentences)
        if n < 2:
            return [0]
        return select_boundaries(
            self.gap_scores(sentences),
            n,
            cutoff=self.cutoff,
            n_segments=expected_segments(n, self.mean_segment_len),
            min_len=self.min_len,
        )
