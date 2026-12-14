"""Lexical retrieval baselines (OWNER: Abhishek).

* ``BM25Retriever``          -- segment-level Okapi BM25 (Robertson & Zaragoza, 2009). Used
                                directly (method ``bm25``) and inside Bijay's HybridRetriever.
* ``KeywordSearchRetriever`` -- the end-to-end baseline "what students do today": Ctrl+F over
                                the raw transcript, returning the timestamp of the matching
                                *sentence*. Build it with ``KeywordSearchRetriever.from_transcript``.

Both satisfy the ``Retriever`` protocol in ``retrieval/base.py``.
"""

from __future__ import annotations

import numpy as np

from lecture_navigator.retrieval.base import to_results
from lecture_navigator.schemas import SearchResult, Segment, Transcript
from lecture_navigator.utils.text import content_words, normalize, tokenize


class BM25Retriever:
    """Okapi BM25 over segments (title + text by default, mirroring DenseRetriever).

    ``rank_bm25.BM25Okapi`` floors negative IDF at ``epsilon * mean_idf``. On a single lecture
    (10-40 segments) many content words occur in > half the segments, so that floor matters;
    we keep the library default for comparability with published BM25 numbers. A matching term
    can therefore score exactly 0 (IDF is 0 for a term in exactly half the segments) or even less,
    so "does the segment match the query" is decided on shared terms, never on the score's sign.
    """

    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75, use_title: bool = True, stem: bool = True):
        self.k1, self.b, self.use_title, self.stem = k1, b, use_title, stem
        self.segments: list[Segment] = []
        self._bm25 = None
        self._terms: list[set[str]] = []

    def _tok(self, text: str) -> list[str]:
        return tokenize(text, remove_stopwords=True, do_stem=self.stem)

    def _doc(self, s: Segment) -> str:
        return f"{s.title}. {s.text}" if (self.use_title and s.title) else s.text

    def index(self, segments: list[Segment]) -> None:
        from rank_bm25 import BM25Okapi

        self.segments = list(segments)
        docs = [self._tok(self._doc(s)) for s in self.segments]
        self._terms = [set(d) for d in docs]
        # BM25Okapi divides by the corpus size and average length; guard empty corpora/docs
        self._bm25 = BM25Okapi([d or ["∅"] for d in docs], k1=self.k1, b=self.b) if docs else None

    def score(self, query: str) -> np.ndarray:
        if self._bm25 is None:
            return np.zeros(0)
        q = self._tok(query)
        if not q:
            return np.zeros(len(self.segments))
        return np.asarray(self._bm25.get_scores(q), dtype=float)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if not self.segments:
            return []
        scores = self.score(query)
        q = set(self._tok(query))
        # stable sort -> ties resolved by position in the lecture (earliest first). Segments
        # sharing no query term are NOT returned: otherwise a low-overlap query would be padded
        # with segments in lecture order, crediting BM25 (and RRF fusions that consume it) with
        # hits it did not earn.
        order = [i for i in np.argsort(-scores, kind="stable") if q & self._terms[i]][:top_k]
        return to_results(self.segments, scores, order)


class KeywordSearchRetriever:
    """Ctrl+F baseline over transcript sentences.

    Scoring models a student typing the query into the transcript's find box:
      1. the exact query phrase occurs in the sentence             -> score 1000 + #keywords
      2. otherwise the number of distinct query keywords that occur -> score #keywords
         (case-insensitive substring match, no stemming -- find boxes do not stem)
    Ties go to the earliest sentence (find-next order). Sentences with no match are NOT
    returned, so a query with no literal overlap yields no results (a miss), as in reality.
    """

    name = "keyword"

    def __init__(self, min_keywords: int = 1):
        self.min_keywords = min_keywords
        self.units: list[Segment] = []
        self._norm: list[str] = []

    @classmethod
    def from_transcript(cls, transcript: Transcript, **kw) -> KeywordSearchRetriever:
        from lecture_navigator.segmentation.predict import sentences_to_segments

        r = cls(**kw)
        r.index(sentences_to_segments(transcript.lecture_id, transcript.sentences, list(range(len(transcript.sentences)))))
        return r

    def index(self, segments: list[Segment]) -> None:
        """Index search units. For the faithful baseline pass one unit per sentence
        (``from_transcript``); passing topic segments gives a "find within segment" variant."""
        self.units = list(segments)
        self._norm = [" " + " ".join(normalize(s.text).split()) + " " for s in self.units]

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if not self.units:
            return []
        phrase = " ".join(normalize(query).strip(" ?.!").split())
        keywords = content_words(query)
        scores = np.zeros(len(self.units))
        for i, text in enumerate(self._norm):
            hits = sum(1 for w in keywords if w in text)
            if phrase and f" {phrase}" in text:
                scores[i] = 1000 + hits
            elif hits >= self.min_keywords:
                scores[i] = hits
        order = [i for i in np.argsort(-scores, kind="stable") if scores[i] > 0][:top_k]
        return to_results(self.units, scores, order)
