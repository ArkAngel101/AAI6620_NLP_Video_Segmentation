#!/usr/bin/env python
"""Preprocess YTSeg into the JSONL files Bijay's training code expects.

Examples
--------
# Full dataset from the Hugging Face Hub (Colab / any machine with HF access):
python scripts/prepare_ytseg.py --source hf

# Quick smoke subset (CPU, minutes):
python scripts/prepare_ytseg.py --source hf --max-videos 200 --out data/processed_smoke

# ASR variants for the ASR-noise experiment (test split only):
python scripts/prepare_ytseg.py --source hf --splits test --variants ref wt wl

# Local copy of the original release (yt_seg.{train,val,test}.json):
python scripts/prepare_ytseg.py --source data/raw/ytseg/partitions
"""

from __future__ import annotations

import argparse
import platform
import sys
import time

from lecture_navigator.data.ytseg import VARIANTS, prepare_split
from lecture_navigator.utils.cli import setup_logging
from lecture_navigator.utils.io import sha1_file, write_json


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="hf", help='"hf" or a local directory / file')
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--variants", nargs="+", default=["ref"], choices=sorted(VARIANTS))
    ap.add_argument("--label-convention", default="auto", choices=["auto", "start", "end"])
    ap.add_argument("--max-videos", type=int, help="random subset per split (seeded)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--window-size", type=int, help="optional overlapping windows (sentences)")
    ap.add_argument("--window-stride", type=int)
    ap.add_argument("--no-titles", action="store_true")
    ap.add_argument("--streaming", action="store_true", help="stream from the Hub (low RAM)")
    a = ap.parse_args(argv)
    setup_logging()

    t0 = time.time()
    reports = []
    for split in a.splits:
        reports.append(
            prepare_split(
                a.source,
                split,
                a.out,
                variants=tuple(a.variants),
                label_convention=a.label_convention,
                max_videos=a.max_videos,
                seed=a.seed,
                window_size=a.window_size,
                window_stride=a.window_stride,
                write_titles=not a.no_titles,
                streaming=a.streaming,
            )
        )
    files = {}
    for r in reports:
        for v in r["variants"].values():
            files[v["file"]] = sha1_file(v["file"])
    write_json(
        f"{a.out}/manifest.json",
        {
            "args": vars(a),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "seconds": round(time.time() - t0, 1),
            "splits": reports,
            "sha1": files,
        },
    )
    for r in reports:
        for var, v in r["variants"].items():
            conv = v["convention"]
            print(
                f"{r['split']:>5}/{var}: {v['videos_kept']:>6} videos  {v['title_pairs']:>7} title pairs  "
                f"labels from {v['label_sources']}  convention={conv['chosen']} "
                f"(marker agreement {conv['agreement']})"
            )
    print(f"manifest -> {a.out}/manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
