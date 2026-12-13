"""TF-IDF keyword pseudo-titles (baseline for the fine-tuned T5 title generator).

Same call signature as ``titling.generate.TitleGenerator.generate`` so the evaluator and the
pipeline can swap them.
"""

from __future__ import annotations

import numpy as np

from lecture_navigator.utils.text import STOPWORDS


class TfidfTitleGenerator:
    """Top-``n_terms`` TF-IDF terms of each segment, joined into a short title.

    IDF source:
      * ``fit(corpus)`` on a background corpus (e.g. YTSeg train segments) -> global IDF;
      * otherwise IDF is fit on the texts passed to ``generate`` (i.e. the lecture's own
        segments), which favours terms that distinguish a segment from its neighbours.
    Bigrams are allowed and suppress the unigrams they contain, so "gradient descent" is not
    followed by "gradient".
    """

    def __init__(self, n_terms: int = 3, ngram_range: tuple[int, int] = (1, 2), max_df: float = 0.8, sep: str = ", "):
        self.n_terms, self.ngram_range, self.max_df, self.sep = n_terms, ngram_range, max_df, sep
        self._vec = None

    def _vectorizer(self, n_docs: int):
        from sklearn.feature_extraction.text import TfidfVectorizer

        return TfidfVectorizer(
            lowercase=True,
            stop_words=sorted(w for w in STOPWORDS if w.isalpha()),
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b",
            ngram_range=self.ngram_range,
            sublinear_tf=True,
            max_df=self.max_df if n_docs >= 3 else 1.0,
        )

    def fit(self, corpus: list[str]) -> TfidfTitleGenerator:
        self._vec = self._vectorizer(len(corpus)).fit(corpus)
        return self

    def generate(self, texts: list[str], **_) -> list[str]:
        if not texts:
            return []
        vec = self._vec
        if vec is None:
            vec = self._vectorizer(len(texts))
            try:
                vec.fit(texts)
            except ValueError:  # empty vocabulary (e.g. all stop words)
                return ["" for _ in texts]
        X = vec.transform(texts)
        vocab = np.asarray(vec.get_feature_names_out())
        out = []
        for r in range(X.shape[0]):
            row = X.getrow(r)
            if row.nnz == 0:
                out.append("")
                continue
            order = row.indices[np.argsort(-row.data, kind="stable")]
            picked: list[str] = []
            for j in order:
                term = vocab[j]
                if any(term in p.split() or p in term.split() or term == p for p in picked):
                    continue
                if any(set(term.split()) & set(p.split()) for p in picked):
                    continue
                picked.append(term)
                if len(picked) == self.n_terms:
                    break
            out.append(self.sep.join(t.title() for t in picked))
        return out
