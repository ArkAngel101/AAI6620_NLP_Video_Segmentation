#!/usr/bin/env python
"""Tune the learned segmenter's operating point FOR RETRIEVAL on the OCW *dev* queries.

The YTSeg-val optimum (WindowDiff) yields ~5-10 chapters per hour-long lecture: good chapters,
but too coarse for "jump to the moment" search (the +/-15 s rule needs a segment to START near
the answer). This sweeps threshold x min_len x local_window on the dev queries only and reports
oracle ceiling, segments/lecture and MRR / Hit@1 per retriever. Never reads the test queries.

    python scripts/tune_learned_retrieval.py --config configs/eval.yaml

Writes outputs/results/learned_retrieval_tuning_dev.{md,csv,json}; copy the chosen params to
`retrieval.segmenter_params.learned` in configs/eval.yaml.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import statistics
from pathlib import Path

from lecture_navigator.data.eval_set import load_queries, load_transcripts
from lecture_navigator.evaluation.factories import RetrieverBank, make_segmenter, segment_transcript
from lecture_navigator.evaluation.retrieval import evaluate_retrieval, oracle_segment_ceiling, summarize
from lecture_navigator.evaluation.tables import write_table
from lecture_navigator.utils.config import load_config
from lecture_navigator.utils.io import write_csv, write_json

GRID = {"threshold": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], "min_len": [3, 5], "local_window": [2, 5]}


def _est(x):
    return x.estimate if hasattr(x, "estimate") else x


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--retrievers", nargs="+", default=["bm25", "dense", "dense_rerank", "hybrid"])
    ap.add_argument("--select-by", default="dense_rerank", help="retriever whose dev MRR picks the params")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    cfg = load_config(a.config)
    r = cfg["retrieval"]
    tol, top_k, ks = r["tolerance_sec"], r["top_k"], r["hit_ks"]
    transcripts = load_transcripts(cfg["paths"]["transcripts"])
    queries = load_queries(cfg["paths"]["queries_dev"])  # dev only, by construction
    bank = RetrieverBank(r)

    rows, best = [], None
    for values in itertools.product(*GRID.values()):
        params = dict(zip(GRID, values))
        seg = make_segmenter("learned", cfg, use_tuned=False, **params)
        by_lec = {lid: segment_transcript(seg, t) for lid, t in transcripts.items()}
        tag = "learned:" + ",".join(f"{k}={v}" for k, v in params.items())
        row = {**params, "segs/lecture": round(statistics.mean(len(v) for v in by_lec.values()), 1),
               "ceiling": round(oracle_segment_ceiling(by_lec, queries, tol), 3)}
        for m in a.retrievers:
            res = evaluate_retrieval(tag, lambda lid, m=m, b=by_lec, t=tag: bank.get(m, lid, b[lid], transcripts[lid], tag=t), queries, tol, top_k, ks)
            s = summarize(res, n_boot=200, seed=cfg["seed"], ks=ks)
            row[f"{m}_mrr"] = round(_est(s["mrr"]), 3)
            row[f"{m}_hit@1"] = round(_est(s["hit@1"]), 3)
        rows.append(row)
        print({k: v for k, v in row.items() if not k.endswith("hit@1")}, flush=True)
        if best is None or row[f"{a.select_by}_mrr"] > best[f"{a.select_by}_mrr"]:
            best = row

    out = Path(cfg["out_dir"])
    cols = ["segs/lecture", "ceiling", *(f"{m}_mrr" for m in a.retrievers), *(f"{m}_hit@1" for m in a.retrievers)]
    table = [{"system": f"t={x['threshold']} min_len={x['min_len']} lw={x['local_window']}", **{c: x[c] for c in cols}} for x in rows]
    md = write_table(out / "learned_retrieval_tuning_dev", table, cols,
                     caption=f"Learned segmenter operating point for retrieval, OCW dev (n={len(queries)}, ±{tol}s). "
                             f"Selected by {a.select_by} MRR.")
    write_csv(out / "learned_retrieval_tuning_dev.csv", rows)
    write_json(out / "learned_retrieval_tuning_dev.json", {"grid": GRID, "select_by": a.select_by, "best": best, "rows": rows})
    print(md)
    print("best:", {k: best[k] for k in GRID}, f"{a.select_by}_mrr={best[f'{a.select_by}_mrr']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
