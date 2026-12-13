"""Retrieval evaluation on the MIT OCW query set.

Correctness rule (proposal Fig. 3): a returned segment is a **hit** iff the timestamp the
player would jump to -- the segment's ``start`` -- lies within the labelled answer range
widened by +/- ``tolerance`` seconds (default 15 s):

        answer_start - tol  <=  segment.start  <=  answer_end + tol

Metrics per query: Hit@k for k in {1, 3, 5} (with one labelled answer per query, "Recall@k" in
the proposal equals Hit@k / Success@k) and reciprocal rank of the first hit within
``mrr_cutoff`` results (0 if none). Corpus metrics are means with 95% bootstrap CIs.

Note what the rule rewards: a coarse segmenter whose segment *contains* the answer but starts
minutes earlier is a miss, because the student would land minutes early. That is intended --
it is what makes the segmentation -> retrieval ablation informative.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from lecture_navigator.evaluation.stats import bootstrap_ci, holm_bonferroni, paired_bootstrap
from lecture_navigator.retrieval.base import Retriever
from lecture_navigator.schemas import SearchResult, Segment

KS = (1, 3, 5)


@dataclass
class Query:
    query_id: str
    lecture_id: str
    query: str
    answer_start: float
    answer_end: float
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> Query:
        known = {"query_id", "lecture_id", "query", "answer_start", "answer_end"}
        return cls(
            query_id=str(d["query_id"]), lecture_id=str(d["lecture_id"]), query=str(d["query"]),
            answer_start=float(d["answer_start"]), answer_end=float(d["answer_end"]),
            extra={k: v for k, v in d.items() if k not in known},
        )


def is_hit(seg_start: float, answer_start: float, answer_end: float, tolerance: float = 15.0) -> bool:
    return (answer_start - tolerance) <= seg_start <= (answer_end + tolerance)


@dataclass
class QueryResult:
    query_id: str
    lecture_id: str
    system: str
    first_hit_rank: int | None
    rr: float
    hits: dict[str, float]
    latency_ms: float
    top1_start: float | None
    top1_segment_id: str | None
    n_results: int

    def flat(self) -> dict:
        d = asdict(self)
        d.update(d.pop("hits"))
        return d


def score_query(results: Sequence[SearchResult], q: Query, tolerance: float = 15.0, mrr_cutoff: int = 10, ks=KS) -> tuple[int | None, float, dict]:
    first = None
    for r in results[:mrr_cutoff]:
        if is_hit(r.segment.start, q.answer_start, q.answer_end, tolerance):
            first = r.rank
            break
    rr = 1.0 / first if first else 0.0
    hits = {f"hit@{k}": float(first is not None and first <= k) for k in ks}
    return first, rr, hits


RetrieverFactory = Callable[[str], Retriever]  # lecture_id -> indexed Retriever


def evaluate_retrieval(
    system: str,
    retriever_for: RetrieverFactory,
    queries: Sequence[Query],
    tolerance: float = 15.0,
    top_k: int = 10,
    ks=KS,
) -> list[QueryResult]:
    """Run every query against the retriever for its lecture (search is per-lecture, as in the
    plugin, which always passes ``lecture_id``)."""
    out = []
    for q in queries:
        r = retriever_for(q.lecture_id)
        t0 = time.perf_counter()
        res = r.search(q.query, top_k=top_k)
        lat = (time.perf_counter() - t0) * 1000
        first, rr, hits = score_query(res, q, tolerance, mrr_cutoff=top_k, ks=ks)
        out.append(
            QueryResult(
                query_id=q.query_id, lecture_id=q.lecture_id, system=system,
                first_hit_rank=first, rr=rr, hits=hits, latency_ms=lat,
                top1_start=res[0].segment.start if res else None,
                top1_segment_id=res[0].segment.segment_id if res else None,
                n_results=len(res),
            )
        )
    return out


def summarize(rows: Sequence[QueryResult], n_boot: int = 10_000, seed: int = 0, ks=KS) -> dict:
    s: dict[str, Any] = {f"hit@{k}": bootstrap_ci([r.hits[f"hit@{k}"] for r in rows], n_boot=n_boot, seed=seed) for k in ks}
    s["mrr"] = bootstrap_ci([r.rr for r in rows], n_boot=n_boot, seed=seed)
    lat = np.array([r.latency_ms for r in rows])
    s["latency_ms_p50"] = float(np.median(lat)) if lat.size else float("nan")
    s["latency_ms_p95"] = float(np.percentile(lat, 95)) if lat.size else float("nan")
    s["queries"] = len(rows)
    return s


def compare_to_baseline(
    per_system: Mapping[str, Sequence[QueryResult]], baseline: str, metric: str = "rr", n_boot: int = 10_000, seed: int = 0
) -> dict[str, dict]:
    """Paired bootstrap of every system vs ``baseline`` on a per-query metric, Holm-corrected."""
    base = {r.query_id: r for r in per_system[baseline]}

    def val(r: QueryResult) -> float:
        return r.rr if metric == "rr" else r.hits[metric]

    out, pvals = {}, {}
    for name, rows in per_system.items():
        if name == baseline:
            continue
        common = [r for r in rows if r.query_id in base]
        a = [val(r) for r in common]
        b = [val(base[r.query_id]) for r in common]
        pr = paired_bootstrap(a, b, n_boot=n_boot, seed=seed)
        out[name] = pr.to_dict()
        pvals[name] = pr.p_value
    for name, h in holm_bonferroni(pvals).items():
        out[name].update({"p_holm": h["p_holm"], "significant": h["reject"]})
    return out


def oracle_segment_ceiling(segments_by_lecture: dict[str, list[Segment]], queries: Sequence[Query], tolerance: float = 15.0) -> float:
    """Fraction of queries for which *any* segment is a hit -- the Hit@k ceiling a segmentation
    allows regardless of the ranker. Reported next to each segmenter in the ablation table."""
    ok = 0
    for q in queries:
        segs = segments_by_lecture.get(q.lecture_id, [])
        ok += any(is_hit(s.start, q.answer_start, q.answer_end, tolerance) for s in segs)
    return ok / len(queries) if queries else float("nan")
