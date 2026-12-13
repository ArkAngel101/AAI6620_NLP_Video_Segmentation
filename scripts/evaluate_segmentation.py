#!/usr/bin/env python
"""Segmentation evaluation on YTSeg: baselines (+ Bijay's learned model) -> F1 / Pk / WindowDiff
with 95% bootstrap CIs.

Protocol (proposal §4.5):
  1. tune each method's small grid on the VALIDATION split      --split val --tune
  2. evaluate the tuned configurations ONCE on the TEST split    --split test

    python scripts/evaluate_segmentation.py --split val --tune --max-videos 300
    python scripts/evaluate_segmentation.py --split test
    python scripts/evaluate_segmentation.py --split test --methods fixed texttiling   # no GPU

Outputs (outputs/results/):  segmentation_<split>.{json,md,csv,tex}, per-doc CSV,
tuned_segmenters.json (from --tune).
"""

from __future__ import annotations

import argparse
import itertools
import logging
import random
import time
from pathlib import Path

from lecture_navigator.data.ytseg import load_videos
from lecture_navigator.evaluation.factories import make_segmenter, resolve_segmenter_params
from lecture_navigator.evaluation.ledger import record_test_run
from lecture_navigator.evaluation.segmentation import evaluate_segmenter
from lecture_navigator.evaluation.stats import paired_bootstrap
from lecture_navigator.evaluation.tables import write_table
from lecture_navigator.utils.cli import checkpoint_exists, setup_logging
from lecture_navigator.utils.config import load_config
from lecture_navigator.utils.io import write_csv, write_json

log = logging.getLogger("evaluate_segmentation")


def load_docs(processed: str, split: str, max_videos: int | None, seed: int):
    vids = load_videos(Path(processed) / f"ytseg_{split}.jsonl")
    if max_videos and max_videos < len(vids):
        vids = random.Random(seed).sample(vids, max_videos)
    return [(v.video_id, v.sentences, v.labels) for v in vids]


def available(name: str, cfg: dict) -> bool:
    if name == "learned":
        d = cfg["segmentation"]["methods"]["learned"]["model_dir"]
        if not checkpoint_exists(d):
            log.warning("skipping 'learned': no model at %s (Bijay's checkpoint not available yet)", d)
            return False
    return True


def tune(cfg, docs, methods, n_boot, seed) -> dict:
    grid_cfg = cfg["segmentation"]["grid"]
    metric = cfg["segmentation"]["tune_metric"]
    best = {}
    for name in methods:
        grid = grid_cfg.get(name)
        if not grid:
            continue
        keys = list(grid)
        trials = []
        for values in itertools.product(*(grid[k] for k in keys)):
            params = dict(zip(keys, values))
            seg = make_segmenter(name, cfg, use_tuned=False, **params)
            agg, _ = evaluate_segmenter(seg, docs, n_boot=200, seed=seed)
            score = agg[metric].estimate
            trials.append((score, params, agg["f1"].estimate))
            log.info("tune %-10s %s -> %s=%.4f f1=%.4f", name, params, metric, score, agg["f1"].estimate)
        lower = metric in ("windowdiff", "pk")
        score, params, f1 = sorted(trials, key=lambda t: t[0] if lower else -t[0])[0]
        best[name] = {"params": params, metric: score, "f1": f1, "trials": len(trials)}
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--tune", action="store_true", help="grid-search on this split (val only)")
    ap.add_argument("--max-videos", type=int)
    ap.add_argument("--n-boot", type=int)
    a = ap.parse_args(argv)
    setup_logging()

    cfg = load_config(a.config)
    seed, n_boot = cfg["seed"], a.n_boot or cfg["n_boot"]
    out = Path(cfg["out_dir"])
    if a.tune and a.split == "test":
        raise SystemExit("refusing to tune on the test split")
    methods = [m for m in (a.methods or list(cfg["segmentation"]["methods"])) if available(m, cfg)]
    docs = load_docs(cfg["paths"]["processed"], a.split, a.max_videos or cfg["segmentation"].get("max_videos"), seed)
    log.info("%d %s documents, methods=%s", len(docs), a.split, methods)

    if a.tune:
        best = tune(cfg, docs, methods, n_boot, seed)
        write_json(cfg["paths"]["tuned"], best)
        print("tuned ->", cfg["paths"]["tuned"])
        for k, v in best.items():
            print(f"  {k:<10} {v['params']}")
    if a.split == "test":
        record_test_run(out, "segmentation", cfg)

    rows: list[dict] = []
    per_doc: list[dict] = []
    results: dict[str, dict] = {}
    per_doc_wd: dict[str, list[float]] = {}
    tol = cfg["segmentation"]["tolerance_sentences"]
    for name in methods:
        seg = make_segmenter(name, cfg)
        t0 = time.time()
        agg, docs_scores = evaluate_segmenter(seg, docs, tolerance=tol, n_boot=n_boot, seed=seed, progress=True)
        agg["seconds"] = round(time.time() - t0, 1)
        results[name] = {"metrics": agg, "params": {k: v for k, v in resolve_segmenter_params(name, cfg).items() if k != "encoder"}}
        rows.append({"system": name, "f1": agg["f1"], f"f1_tol{tol}": agg[f"f1_tol{tol}"], "pk": agg["pk"], "windowdiff": agg["windowdiff"],
                     "segs/doc": f"{agg['hyp_segments_per_doc']:.1f}"})
        per_doc += [{"system": name, **d.__dict__} for d in docs_scores]
        per_doc_wd[name] = [d.windowdiff for d in docs_scores]

    # paired comparisons on per-document WindowDiff vs the fixed-window baseline
    if "fixed" in per_doc_wd:
        for name, wd in per_doc_wd.items():
            if name != "fixed":
                results[name]["vs_fixed_windowdiff"] = paired_bootstrap(wd, per_doc_wd["fixed"], n_boot=n_boot, seed=seed).to_dict()

    ref_segs = sum(sum(lbl) for _, _, lbl in docs) / max(1, len(docs))
    rows.append({"system": "(reference)", "segs/doc": f"{ref_segs:.1f}"})
    stem = out / f"segmentation_{a.split}"
    md = write_table(stem, rows, ["f1", f"f1_tol{tol}", "pk", "windowdiff", "segs/doc"],
                     caption=f"Topic segmentation on YTSeg {a.split} ({len(docs)} videos; 95% bootstrap CIs)")
    write_json(stem.with_suffix(".json"), {"split": a.split, "documents": len(docs), "results": results})
    write_csv(out / f"segmentation_{a.split}_per_doc.csv", per_doc)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
