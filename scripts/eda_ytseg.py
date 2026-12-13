#!/usr/bin/env python
"""YTSeg exploratory data analysis -> outputs/eda/ (JSON, Markdown table, histograms).

    python scripts/eda_ytseg.py --processed data/processed --out outputs/eda

`recommendations` in the JSON (fixed-window N, min segment length) are computed on the TRAIN
split only and are what scripts/evaluate_segmentation.py uses by default.
"""

from __future__ import annotations

import argparse

from lecture_navigator.data.eda import run_eda


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--out", default="outputs/eda")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    res = run_eda(a.processed, a.out, tuple(a.splits), make_plots=not a.no_plots)
    print(open(f"{a.out}/ytseg_eda.md").read())
    if res.get("plots"):
        print("plots:", *res["plots"], sep="\n  ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
