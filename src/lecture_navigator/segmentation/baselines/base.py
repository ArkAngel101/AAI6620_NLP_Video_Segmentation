"""Segmenter interface + shared boundary-selection utilities.

Every segmenter (baselines AND Bijay's learned model, via ``LearnedSegmenter``) maps a list of
sentences to sorted segment-start indices that always begin with 0 -- exactly the output format
of ``segmentation.predict.pick_boundaries`` -- so the evaluation code is method-agnostic.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Segmenter(Protocol):
    name: str

    def segment(self, sentences: list[str], times: list[tuple[float, float]] | None = None) -> list[int]:
        """Return sorted segment-start sentence indices, always starting with 0."""
        ...


def normalize_starts(starts, n: int) -> list[int]:
    """Sort, de-duplicate, clip to [0, n) and force a leading 0."""
    if n <= 0:
        return [0]
    s = sorted({int(i) for i in starts if 0 < int(i) < n})
    return [0] + s


def smooth(x: np.ndarray, width: int) -> np.ndarray:
    """Centered moving average with edge-aware normalisation (width = half-window)."""
    x = np.asarray(x, dtype=float)
    if width <= 0 or x.size == 0:
        return x
    # windowed sums via cumulative sums: output length always equals input length (np.convolve
    # with mode="same" returns max(len(x), kernel) values, which broke documents with fewer
    # gaps than the kernel width)
    n = x.size
    c = np.r_[0.0, np.cumsum(x)]
    lo = np.clip(np.arange(n) - width, 0, n)
    hi = np.clip(np.arange(n) + width + 1, 0, n)
    return (c[hi] - c[lo]) / (hi - lo)


def depth_scores(sim: np.ndarray) -> np.ndarray:
    """TextTiling depth: for each gap, climb to the highest similarity on each side.

    depth[i] = (left_peak - sim[i]) + (right_peak - sim[i]); high depth = deep valley = topic shift.
    """
    n = sim.size
    depth = np.zeros(n)
    for i in range(n):
        lp = sim[i]
        j = i - 1
        while j >= 0 and sim[j] >= lp:
            lp = sim[j]
            j -= 1
        rp = sim[i]
        j = i + 1
        while j < n and sim[j] >= rp:
            rp = sim[j]
            j += 1
        depth[i] = (lp - sim[i]) + (rp - sim[i])
    return depth


def select_boundaries(
    scores: np.ndarray,
    n_sentences: int,
    *,
    threshold: float | None = None,
    cutoff: str = "hc",
    n_segments: int | None = None,
    min_len: int = 1,
) -> list[int]:
    """Pick segment starts from per-gap scores (``scores[g]`` = score of the gap *before*
    sentence ``g + 1``, i.e. ``len(scores) == n_sentences - 1``).

    Candidates are local maxima of ``scores``. Selection, in priority order:
      * ``n_segments``: keep the top ``n_segments - 1`` candidates (respecting ``min_len``);
      * ``threshold``: keep candidates with score >= threshold;
      * ``cutoff``: Hearst's rule over all gap scores -- "hc" mean - sd/2, "lc" mean - sd.
    Greedy by score so the strongest boundaries win ``min_len`` conflicts.
    """
    m = n_sentences - 1
    if m <= 0:
        return [0]
    s = np.asarray(scores, dtype=float)
    if s.size != m:  # a real check, not an assert: `python -O` would silently misalign gaps
        raise ValueError(f"expected {m} gap scores, got {s.size}")
    left = np.r_[-np.inf, s[:-1]]
    right = np.r_[s[1:], -np.inf]
    cand = np.where((s >= left) & (s >= right) & (s > 0))[0]
    if cand.size == 0:
        return [0]
    if n_segments is None:
        if threshold is None:
            # Hearst (1997) / NLTK: boundary where depth > mean - sd/2 ("hc", high cut-off) or
            # > mean - sd ("lc", low cut-off), with mean/sd over ALL gap scores. (Computing them
            # over the candidate peaks only is unstable: when the true boundaries have nearly
            # equal depth, the sd is ~1e-4 and rounding decides which boundaries survive.)
            mult = {"hc": 0.5, "lc": 1.0}[cutoff]
            threshold = s.mean() - mult * s.std()
        cand = cand[s[cand] >= threshold]
    order = cand[np.argsort(-s[cand], kind="stable")]
    chosen: list[int] = []
    limit = (n_segments - 1) if n_segments is not None else len(order)
    if limit <= 0:  # one segment requested -> no boundaries
        return [0]
    for g in order:
        b = int(g) + 1  # gap g sits before sentence g+1
        if b < min_len or n_sentences - b < min_len:
            continue
        if all(abs(b - c) >= min_len for c in chosen):
            chosen.append(b)
            if len(chosen) >= limit:
                break
    return normalize_starts(chosen, n_sentences)


def expected_segments(n_sentences: int, mean_segment_len: float | None) -> int | None:
    if not mean_segment_len:
        return None
    return max(1, int(round(n_sentences / mean_segment_len)))
