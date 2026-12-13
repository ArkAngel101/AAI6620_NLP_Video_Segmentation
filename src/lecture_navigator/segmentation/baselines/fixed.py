"""Fixed-length window baseline: a boundary every N sentences (or every S seconds)."""

from __future__ import annotations

from lecture_navigator.segmentation.baselines.base import normalize_starts


class FixedWindowSegmenter:
    """Content-blind lower bound.

    ``window`` (sentences) should come from the TRAIN split's median segment length
    (``outputs/eda/ytseg_eda.json -> recommendations.fixed_window_sentences``), never from test.
    If ``seconds`` is given and timestamps are passed, windows are time-based instead -- the
    natural choice for the plugin demo, where users think in minutes, not sentences.
    """

    def __init__(self, window: int = 20, seconds: float | None = None):
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window, self.seconds = int(window), seconds
        self.name = f"fixed_{int(seconds)}s" if seconds else f"fixed_{self.window}"

    def segment(self, sentences: list[str], times: list[tuple[float, float]] | None = None) -> list[int]:
        n = len(sentences)
        if self.seconds and times:
            starts, next_t = [0], times[0][0] + self.seconds
            for i in range(1, n):
                if times[i][0] >= next_t:
                    starts.append(i)
                    next_t = times[i][0] + self.seconds
            return normalize_starts(starts, n)
        return normalize_starts(range(0, n, self.window), n)
