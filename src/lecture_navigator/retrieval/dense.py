"""Dense retrieval with Sentence-BERT embeddings (cosine similarity)."""

from __future__ import annotations

import numpy as np

from lecture_navigator.retrieval.base import to_results
from lecture_navigator.schemas import Segment, SearchResult


class DenseRetriever:
    name = "dense"

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
        use_title: bool = True,
    ):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.use_title = use_title
        self.segments: list[Segment] = []
        self.emb: np.ndarray | None = None

    def _doc(self, s: Segment) -> str:
        return f"{s.title}. {s.text}" if (self.use_title and s.title) else s.text

    def index(self, segments: list[Segment]) -> None:
        self.segments = list(segments)
        self.emb = self.model.encode(
            [self._doc(s) for s in segments],
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def score(self, query: str) -> np.ndarray:
        q = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        return self.emb @ q

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if self.emb is None or not len(self.segments):
            return []
        scores = self.score(query)
        order = np.argsort(-scores)[:top_k]
        return to_results(self.segments, scores, order)
