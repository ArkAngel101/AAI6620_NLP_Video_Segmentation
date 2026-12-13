#!/usr/bin/env python
"""Title generation on YTSeg[Titles] test: TF-IDF keywords vs fine-tuned T5-small.

    python scripts/evaluate_titles.py                       # ROUGE-L (+ T5 if checkpoint exists)
    python scripts/evaluate_titles.py --bertscore            # + BERTScore (GPU recommended)
    python scripts/evaluate_titles.py --rating-sheet         # blinded 30-item sheet for manual 1-3 ratings
    python scripts/evaluate_titles.py --score-ratings outputs/results/titles_rating_rater1.csv outputs/results/titles_rating_rater2.csv

The TF-IDF IDF table is fit on TRAIN segments (never test).
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

from lecture_navigator.evaluation.ledger import record_test_run
from lecture_navigator.evaluation.stats import paired_bootstrap
from lecture_navigator.evaluation.tables import write_table
from lecture_navigator.evaluation.titles import RATING_GUIDE, evaluate_titles, make_rating_sheet, score_rating_sheets
from lecture_navigator.titling.tfidf import TfidfTitleGenerator
from lecture_navigator.utils.cli import checkpoint_exists, setup_logging
from lecture_navigator.utils.config import load_config
from lecture_navigator.utils.io import read_csv, read_jsonl, write_csv, write_json

log = logging.getLogger("evaluate_titles")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--max-examples", type=int)
    ap.add_argument("--bertscore", action="store_true")
    ap.add_argument("--rating-sheet", action="store_true")
    ap.add_argument("--score-ratings", nargs="+", metavar="CSV")
    a = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(a.config)
    tcfg, out, seed = cfg["titles"], Path(cfg["out_dir"]), cfg["seed"]

    if a.score_ratings:
        key = read_csv(out / "titles_rating_key.csv")
        res = score_rating_sheets([read_csv(p) for p in a.score_ratings], key)
        write_json(out / "titles_manual_ratings.json", res)
        for k, v in res.items():
            print(k, v)
        return 0

    processed = Path(cfg["paths"]["processed"])
    rows = read_jsonl(processed / f"ytseg_titles_{a.split}.jsonl")
    n = a.max_examples or tcfg.get("max_examples")
    if n and n < len(rows):
        rows = random.Random(seed).sample(rows, n)
    texts, refs = [r["text"] for r in rows], [r["title"] for r in rows]
    if a.split == "test" and not a.rating_sheet:
        record_test_run(out, "titles", cfg)

    train = processed / "ytseg_titles_train.jsonl"
    tfidf = TfidfTitleGenerator()
    if train.exists():
        corpus = [r["text"] for r in read_jsonl(train)]
        tfidf.fit(random.Random(seed).sample(corpus, min(20000, len(corpus))))
    else:
        log.warning("no train titles file: TF-IDF IDF fit on the evaluation texts themselves")
    preds = {"tfidf": tfidf.generate(texts)}

    t5_dir = Path(tcfg["t5_model_dir"])
    if checkpoint_exists(t5_dir):
        from lecture_navigator.titling.generate import TitleGenerator

        preds["t5"] = TitleGenerator(str(t5_dir)).generate(texts)
    else:
        log.warning("T5 checkpoint not found at %s: evaluating the TF-IDF baseline only", t5_dir)

    if a.rating_sheet:
        items = [{"id": f"t{i}", "text": t, "reference": r, **{s: p[i] for s, p in preds.items()}} for i, (t, r) in enumerate(zip(texts, refs))]
        sheet, key = make_rating_sheet(items, list(preds), n=tcfg.get("manual_sample", 30), seed=seed)
        write_csv(out / "titles_rating_sheet.csv", sheet)
        write_csv(out / "titles_rating_key.csv", key)
        (out / "titles_rating_GUIDE.txt").write_text(RATING_GUIDE + "\n")
        print(f"rating sheet -> {out/'titles_rating_sheet.csv'} (give raters this + the GUIDE, keep the key private)")
        return 0

    table, results, per = [], {}, {}
    for system, p in preds.items():
        agg, per[system] = evaluate_titles(
            p, refs, use_bertscore=a.bertscore, n_boot=cfg["n_boot"], seed=seed,
            **({"model_type": tcfg["bertscore_model"]} if a.bertscore else {}),
        )
        results[system] = {k: v.to_dict() for k, v in agg.items()}
        table.append({"system": system, "rougeL": agg["rougeL"], "bertscore_f1": agg.get("bertscore_f1"), "words": agg["pred_len_words"]})
    if {"t5", "tfidf"} <= set(per):
        results["t5_vs_tfidf_rougeL"] = paired_bootstrap(per["t5"]["rougeL"], per["tfidf"]["rougeL"], n_boot=cfg["n_boot"], seed=seed).to_dict()
    ref_words = sum(len(r.split()) for r in refs) / len(refs)
    table.append({"system": "(creator titles)", "words": ref_words})
    stem = out / f"titles_{a.split}"
    md = write_table(stem, table, ["rougeL", "bertscore_f1", "words"], caption=f"Title generation on YTSeg[Titles] {a.split} (n={len(refs)})")
    write_json(stem.with_suffix(".json"), {"n": len(refs), "results": results})
    write_csv(out / f"titles_{a.split}_examples.csv", [{"reference": r, **{s: p[i] for s, p in preds.items()}} for i, r in enumerate(refs[:200])])
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
