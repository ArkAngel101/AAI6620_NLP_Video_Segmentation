"""Sentence-gap dataset for the boundary classifier.

Input contract (produced by Abhishek's preprocessing, see docs/interfaces.md):
    one JSON object per line:
    {"video_id": str, "sentences": [str, ...], "labels": [0/1, ...]}
    labels[i] == 1  <=>  sentence i is the FIRST sentence of a new chapter.

Each training example is the gap *before* sentence i: `left_context` sentences before
the gap and `right_context` sentences after it, joined with the tokenizer's SEP token.
"""

from __future__ import annotations

from pathlib import Path

from torch.utils.data import Dataset

from lecture_navigator.segmentation.gaps import make_gap_text, read_jsonl


class BoundaryDataset(Dataset):
    def __init__(
        self,
        path: str | Path,
        tokenizer,
        left_context: int = 3,
        right_context: int = 3,
        max_length: int = 256,
        max_videos: int | None = None,
        neg_pos_ratio: float | None = None,
        seed: int = 42,
    ):
        """
        neg_pos_ratio: if set, subsample negatives per video to this ratio (train only).
        Boundaries are rare (~1 per 100+ sentences) so the full set is extremely imbalanced.
        """
        import random

        rng = random.Random(seed)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples: list[tuple[str, int]] = []
        sep = tokenizer.sep_token or "[SEP]"

        for vi, video in enumerate(read_jsonl(path)):
            if max_videos is not None and vi >= max_videos:
                break
            sents, labels = video["sentences"], video["labels"]
            assert len(sents) == len(labels), f"length mismatch in {video.get('video_id')}"
            pos = [(i, 1) for i in range(1, len(sents)) if labels[i] == 1]
            neg = [(i, 0) for i in range(1, len(sents)) if labels[i] == 0]
            if neg_pos_ratio is not None and pos:
                k = min(len(neg), int(len(pos) * neg_pos_ratio))
                neg = rng.sample(neg, k)
            for gap, y in pos + neg:
                self.examples.append((make_gap_text(sents, gap, left_context, right_context, sep), y))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        text, y = self.examples[idx]
        enc = self.tokenizer(text, truncation=True, max_length=self.max_length)
        enc["labels"] = y
        return enc
