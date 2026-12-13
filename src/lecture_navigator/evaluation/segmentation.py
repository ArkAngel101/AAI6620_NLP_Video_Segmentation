"""Segmentation metrics: boundary P/R/F1, Pk (Beeferman et al., 1999), WindowDiff (Pevzner &
Hearst, 2002), plus a corpus-level evaluator with bootstrap CIs.

Representation: a segmentation of ``n`` sentences is a sorted list of segment-start indices
that begins with 0 (the output of every Segmenter). A *boundary* is a start index > 0, i.e. the
gap before that sentence.

Conventions (stated in the report):
  * k for Pk/WindowDiff = round(mean reference segment length / 2), at least 2, computed per
    document from the reference (standard; matches ``segeval``'s window size definition).
  * Pk/WindowDiff are macro-averaged over documents; boundary P/R/F1 are micro-averaged
    (TP/FP/FN pooled over documents), with an optional +/- ``tolerance`` sentence window and
    one-to-one matching.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from lecture_navigator.evaluation.stats import CI, bootstrap_ci, bootstrap_ci_fn


def starts_to_labels(starts: Sequence[int], n: int) -> list[int]:
    lab = [0] * n
    for s in starts:
        if 0 <= s < n:
            lab[s] = 1
    if n:
        lab[0] = 1
    return lab


def labels_to_starts(labels: Sequence[int]) -> list[int]:
    return [0] + [i for i, y in enumerate(labels) if y and i > 0]


def _seg_ids(starts: Sequence[int], n: int) -> np.ndarray:
    lab = np.zeros(n, dtype=int)
    for s in starts:
        if 0 < s < n:
            lab[s] = 1
    return np.cumsum(lab)


def window_size(ref_starts: Sequence[int], n: int) -> int:
    n_seg = max(1, len([s for s in ref_starts if 0 < s < n]) + 1)
    return max(2, int(round(n / n_seg / 2)))


def pk(ref: Sequence[int], hyp: Sequence[int], n: int, k: int | None = None) -> float:
    """Probability that two sentences k apart are inconsistently classified (lower = better)."""
    if n < 2:
        return 0.0
    k = min(k or window_size(ref, n), n - 1)
    r, h = _seg_ids(ref, n), _seg_ids(hyp, n)
    same_r = r[:-k] == r[k:]
    same_h = h[:-k] == h[k:]
    return float(np.mean(same_r != same_h))


def windowdiff(ref: Sequence[int], hyp: Sequence[int], n: int, k: int | None = None) -> float:
    """Fraction of windows of size k whose boundary COUNTS differ (lower = better)."""
    if n < 2:
        return 0.0
    k = min(k or window_size(ref, n), n - 1)
    rb = np.zeros(n, dtype=int)
    hb = np.zeros(n, dtype=int)
    for s in ref:
        if 0 < s < n:
            rb[s] = 1
    for s in hyp:
        if 0 < s < n:
            hb[s] = 1
    # boundaries strictly inside the window (i, i+k]  <=>  starts j with i < j <= i+k
    rc, hc = np.cumsum(rb), np.cumsum(hb)
    r_cnt = rc[k:] - rc[:-k]
    h_cnt = hc[k:] - hc[:-k]
    return float(np.mean(r_cnt != h_cnt))


def boundary_counts(ref: Sequence[int], hyp: Sequence[int], tolerance: int = 0) -> tuple[int, int, int]:
    """(TP, FP, FN) with one-to-one matching of boundaries within +/- tolerance sentences."""
    r = sorted({s for s in ref if s > 0})
    h = sorted({s for s in hyp if s > 0})
    if tolerance == 0:
        tp = len(set(r) & set(h))
        return tp, len(h) - tp, len(r) - tp
    used = set()
    tp = 0
    # greedy by distance: closest pairs matched first
    pairs = sorted((abs(a - b), a, b) for a in r for b in h if abs(a - b) <= tolerance)
    matched_r = set()
    for _, a, b in pairs:
        if a in matched_r or b in used:
            continue
        matched_r.add(a)
        used.add(b)
        tp += 1
    return tp, len(h) - tp, len(r) - tp


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


@dataclass
class DocScore:
    doc_id: str
    n: int
    n_ref_segments: int
    n_hyp_segments: int
    pk: float
    windowdiff: float
    tp: int
    fp: int
    fn: int
    tp_tol: int
    fp_tol: int
    fn_tol: int


def score_document(doc_id: str, ref: Sequence[int], hyp: Sequence[int], n: int, tolerance: int = 2) -> DocScore:
    tp, fp, fn = boundary_counts(ref, hyp, 0)
    tpt, fpt, fnt = boundary_counts(ref, hyp, tolerance)
    return DocScore(
        doc_id=doc_id, n=n,
        n_ref_segments=len([s for s in ref if 0 < s < n]) + 1,
        n_hyp_segments=len([s for s in hyp if 0 < s < n]) + 1,
        pk=pk(ref, hyp, n), windowdiff=windowdiff(ref, hyp, n),
        tp=tp, fp=fp, fn=fn, tp_tol=tpt, fp_tol=fpt, fn_tol=fnt,
    )


def aggregate(docs: list[DocScore], n_boot: int = 2000, seed: int = 0, tolerance: int = 2) -> dict:
    """Corpus metrics with 95% bootstrap CIs over documents."""
    if not docs:
        return {}
    tp = np.array([d.tp for d in docs])
    fp = np.array([d.fp for d in docs])
    fn = np.array([d.fn for d in docs])
    tpt = np.array([d.tp_tol for d in docs])
    fpt = np.array([d.fp_tol for d in docs])
    fnt = np.array([d.fn_tol for d in docs])

    def f1_of(t, f_, n_):
        return lambda idx: prf(int(t[idx].sum()), int(f_[idx].sum()), int(n_[idx].sum()))[2]

    p, r, f = prf(int(tp.sum()), int(fp.sum()), int(fn.sum()))
    out: dict[str, CI | float | int] = {
        "docs": len(docs),
        "precision": p,
        "recall": r,
        "f1": bootstrap_ci_fn(len(docs), f1_of(tp, fp, fn), n_boot=n_boot, seed=seed),
        f"f1_tol{tolerance}": bootstrap_ci_fn(len(docs), f1_of(tpt, fpt, fnt), n_boot=n_boot, seed=seed),
        "pk": bootstrap_ci([d.pk for d in docs], n_boot=n_boot, seed=seed),
        "windowdiff": bootstrap_ci([d.windowdiff for d in docs], n_boot=n_boot, seed=seed),
        "hyp_segments_per_doc": float(np.mean([d.n_hyp_segments for d in docs])),
        "ref_segments_per_doc": float(np.mean([d.n_ref_segments for d in docs])),
    }
    return out


def evaluate_segmenter(
    segmenter,
    documents: list[tuple[str, list[str], list[int]]],
    tolerance: int = 2,
    n_boot: int = 2000,
    seed: int = 0,
    progress: bool = False,
) -> tuple[dict, list[DocScore]]:
    """``documents`` = [(doc_id, sentences, gold_start_labels)]; returns (aggregate, per-doc)."""
    docs = []
    it = documents
    if progress:
        try:
            from tqdm import tqdm

            it = tqdm(documents, desc=getattr(segmenter, "name", "segmenter"))
        except ImportError:
            pass
    for doc_id, sents, labels in it:
        ref = labels_to_starts(labels)
        hyp = segmenter.segment(sents)
        docs.append(score_document(doc_id, ref, hyp, len(sents), tolerance))
    return aggregate(docs, n_boot=n_boot, seed=seed, tolerance=tolerance), docs
