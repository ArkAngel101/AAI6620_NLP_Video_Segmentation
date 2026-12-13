#!/usr/bin/env python
"""Retrieval evaluation on the MIT OCW query set = the segmentation -> retrieval ablation.

Every (segmenter x retriever) pair is evaluated on the same queries with the +/-15 s rule.
The raw-transcript keyword search baseline is segmenter-independent. Each system is compared
with the baseline by a paired bootstrap on per-query reciprocal rank (Holm-corrected).

    python scripts/evaluate_retrieval.py --split dev                     # tune / iterate
    python scripts/evaluate_retrieval.py --split test                    # once, at the end
    python scripts/evaluate_retrieval.py --split dev --retrievers keyword bm25 --segmenters fixed_time texttiling   # CPU-only

Outputs: outputs/results/retrieval_<split>.{md,csv,tex,json}, retrieval_<split>_per_query.csv
(the error-analysis input), and segments_<split>/<segmenter>.json (inspectable segmentations).
"""

from __future__ import annotations

import argparse
import logging
import statistics
from pathlib import Path

from lecture_navigator.data.eval_set import load_queries, load_transcripts
from lecture_navigator.evaluation.factories import (
    RetrieverBank,
    add_titles,
    eda_recommendations,
    make_segmenter,
    segment_transcript,
)
from lecture_navigator.evaluation.ledger import record_test_run
from lecture_navigator.evaluation.retrieval import compare_to_baseline, evaluate_retrieval, oracle_segment_ceiling, summarize
from lecture_navigator.evaluation.tables import write_table
from lecture_navigator.segmentation.baselines import FixedWindowSegmenter
from lecture_navigator.utils.cli import checkpoint_exists, setup_logging
from lecture_navigator.utils.config import load_config
from lecture_navigator.utils.io import write_csv, write_json

log = logging.getLogger("evaluate_retrieval")


def build_segmentations(names, cfg, transcripts) -> dict[str, dict]:
    segs: dict[str, dict] = {}
    rcfg = cfg["retrieval"]
    for name in names:
        if name == "fixed_time":
            continue
        if name == "learned" and not checkpoint_exists(cfg["segmentation"]["methods"]["learned"]["model_dir"]):
            log.warning("skipping 'learned' segmenter: Bijay's checkpoint not found")
            continue
        seg = make_segmenter(name, cfg)
        segs[name] = {lid: segment_transcript(seg, t) for lid, t in transcripts.items()}
    if "fixed_time" in names:
        sec = rcfg.get("fixed_time_seconds", "auto")
        if sec == "auto":
            # median YTSeg *train* chapter duration: independent of every system being compared
            sec = eda_recommendations(cfg).get("fixed_window_seconds") or 180
            log.info("fixed_time window = %ss (median YTSeg train chapter, or 180 s default)", sec)
        seg = FixedWindowSegmenter(seconds=float(sec))
        segs[f"fixed_{int(sec)}s"] = {lid: segment_transcript(seg, t) for lid, t in transcripts.items()}
    return segs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--segmenters", nargs="+")
    ap.add_argument("--retrievers", nargs="+")
    ap.add_argument("--titles", choices=["none", "tfidf", "t5"])
    ap.add_argument("--n-boot", type=int)
    a = ap.parse_args(argv)
    setup_logging()

    cfg = load_config(a.config)
    rcfg = cfg["retrieval"]
    n_boot, seed = a.n_boot or cfg["n_boot"], cfg["seed"]
    tol, top_k = rcfg["tolerance_sec"], rcfg["top_k"]
    titles = a.titles or rcfg.get("titles", "none")
    out = Path(cfg["out_dir"])

    transcripts = load_transcripts(cfg["paths"]["transcripts"])
    queries = load_queries(cfg["paths"][f"queries_{a.split}"])
    missing = {q.lecture_id for q in queries} - set(transcripts)
    if missing:
        raise SystemExit(f"queries reference lectures without transcripts: {sorted(missing)}")
    if a.split == "test":
        record_test_run(out, "retrieval", cfg)
    log.info("%d %s queries over %d lectures", len(queries), a.split, len(transcripts))

    segmentations = build_segmentations(a.segmenters or rcfg["segmenters"], cfg, transcripts)
    for name, by_lec in segmentations.items():
        add_titles(by_lec, titles, cfg)
        write_json(out / f"segments_{a.split}" / f"{name}.json", {lid: [s.model_dump() for s in ss] for lid, ss in by_lec.items()})

    bank = RetrieverBank(rcfg)
    retrievers = a.retrievers or rcfg["retrievers"]
    per_system: dict[str, list] = {}
    rows: list[dict] = []
    summary: dict[str, dict] = {}

    def factory(method: str, seg_name: str = "", by_lec: dict | None = None):
        """lecture_id -> indexed retriever for one (segmentation, method) system."""
        return lambda lid: bank.get(method, lid, (by_lec or {}).get(lid), transcripts[lid], tag=seg_name)

    if "keyword" in retrievers:
        name = "keyword (raw transcript)"
        per_system[name] = evaluate_retrieval(name, factory("keyword"), queries, tol, top_k)
    for seg_name, by_lec in segmentations.items():
        ceiling = oracle_segment_ceiling(by_lec, queries, tol)
        n_segs = statistics.mean(len(v) for v in by_lec.values())
        for r in retrievers:
            if r == "keyword":
                continue
            name = f"{seg_name} + {r}"
            per_system[name] = evaluate_retrieval(name, factory(r, seg_name, by_lec), queries, tol, top_k)
            summary[name] = {"segmenter": seg_name, "retriever": r, "ceiling": ceiling, "segments_per_lecture": n_segs}

    baseline = next((k for k in per_system if k.startswith(rcfg.get("baseline", "keyword"))), next(iter(per_system)))
    cmp = compare_to_baseline(per_system, baseline, metric="rr", n_boot=n_boot, seed=seed)
    for name, res in per_system.items():
        s = summarize(res, n_boot=n_boot, seed=seed)
        meta = summary.get(name, {"segmenter": "–", "retriever": "keyword", "ceiling": None, "segments_per_lecture": None})
        c = cmp.get(name, {})
        rows.append({
            "system": name, "hit@1": s["hit@1"], "hit@3": s["hit@3"], "hit@5": s["hit@5"], "mrr": s["mrr"],
            "Δmrr vs base": (f"{c['mean_diff']:+.3f}{'*' if c.get('significant') else ''}" if c else "–"),
            "ceiling": meta["ceiling"], "latency_p50_ms": s["latency_ms_p50"],
        })
        summary.setdefault(name, meta).update({"metrics": {k: (v.to_dict() if hasattr(v, "to_dict") else v) for k, v in s.items()}, "vs_baseline": c})

    stem = out / f"retrieval_{a.split}"
    md = write_table(
        stem, rows, ["hit@1", "hit@3", "hit@5", "mrr", "Δmrr vs base", "ceiling", "latency_p50_ms"],
        caption=f"Retrieval on MIT OCW {a.split} queries (n={len(queries)}, ±{tol}s rule, titles={titles}). "
                f"* = paired bootstrap vs '{baseline}' significant after Holm correction. 'ceiling' = share of queries any segment can hit.",
    )
    write_json(stem.with_suffix(".json"), {"split": a.split, "queries": len(queries), "baseline": baseline, "titles": titles, "systems": summary})
    write_csv(out / f"retrieval_{a.split}_per_query.csv", [r.flat() for rs in per_system.values() for r in rs])
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
