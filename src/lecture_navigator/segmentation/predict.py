"""Inference: sentences -> boundary probabilities -> segments."""

from __future__ import annotations

import numpy as np

from lecture_navigator.schemas import Segment, Sentence
from lecture_navigator.segmentation.gaps import make_gap_text


class BoundaryPredictor:
    def __init__(
        self,
        model_dir: str,
        left_context: int = 3,
        right_context: int = 3,
        max_length: int = 256,
        batch_size: int = 64,
        device: str | None = None,
    ):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()
        self.left, self.right = left_context, right_context
        self.max_length, self.batch_size = max_length, batch_size

    def boundary_probs(self, sentences: list[str]) -> np.ndarray:
        with self._torch.no_grad():
            return self._boundary_probs(sentences)

    def _boundary_probs(self, sentences: list[str]) -> np.ndarray:
        """probs[i] = P(sentence i starts a new segment); probs[0] = 1 by convention."""
        sep = self.tokenizer.sep_token or "[SEP]"
        gaps = list(range(1, len(sentences)))
        texts = [make_gap_text(sentences, g, self.left, self.right, sep) for g in gaps]
        probs = np.zeros(len(sentences), dtype=np.float32)
        probs[0] = 1.0
        for i in range(0, len(texts), self.batch_size):
            enc = self.tokenizer(
                texts[i : i + self.batch_size],
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            p = self._torch.softmax(self.model(**enc).logits, dim=-1)[:, 1].cpu().numpy()
            probs[1 + i : 1 + i + len(p)] = p
        return probs


def pick_boundaries(
    probs: np.ndarray, threshold: float = 0.5, min_len: int = 10, local_window: int = 5
) -> list[int]:
    """Indices of sentences that start a segment (always includes 0).

    A gap is kept if p >= threshold, it is the local maximum within +/- local_window sentences,
    and it is at least `min_len` sentences after the previous kept boundary.
    """
    cands = [
        i
        for i in range(1, len(probs))
        if probs[i] >= threshold
        and probs[i] == probs[max(1, i - local_window) : i + local_window + 1].max()
    ]
    starts = [0]
    for i in cands:
        if i - starts[-1] >= min_len:
            starts.append(i)
    return starts


def sentences_to_segments(
    lecture_id: str, sentences: list[Sentence], starts: list[int]
) -> list[Segment]:
    segs = []
    ends = starts[1:] + [len(sentences)]
    for k, (s, e) in enumerate(zip(starts, ends)):
        chunk = sentences[s:e]
        segs.append(
            Segment(
                segment_id=f"{lecture_id}:{k}",
                lecture_id=lecture_id,
                start=chunk[0].start,
                end=chunk[-1].end,
                sent_start=s,
                sent_end=e,
                text=" ".join(x.text for x in chunk),
            )
        )
    return segs
