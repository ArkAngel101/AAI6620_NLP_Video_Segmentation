#!/usr/bin/env python
"""Build the API's segment index with BASELINE components (no trained models needed).

Writes the same index format as Bijay's scripts/build_index.py, so the FastAPI backend and the
plugin can be demoed and user-tested before -- or independently of -- the fine-tuned models.
Segments get TF-IDF titles, which the plugin labels "auto-generated".

    python scripts/build_baseline_index.py data/eval/transcripts/*.json --segmenter texttiling
    python scripts/build_baseline_index.py data/eval/transcripts/*.json --segmenter fixed --seconds 180
    LN_CONFIG=configs/pipeline.yaml python scripts/serve.py      # loads outputs/index.json
    # then search with "method": "bm25" (no model downloads) or "dense" etc.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lecture_navigator.evaluation.factories import make_segmenter, segment_transcript
from lecture_navigator.schemas import Transcript
from lecture_navigator.segmentation.baselines import FixedWindowSegmenter
from lecture_navigator.titling.tfidf import TfidfTitleGenerator
from lecture_navigator.utils.config import load_config
from lecture_navigator.utils.io import write_json


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("transcripts", nargs="+")
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--segmenter", default="texttiling", choices=["fixed", "texttiling", "embedding", "learned"])
    ap.add_argument("--seconds", type=float, default=180, help="window length for --segmenter fixed")
    ap.add_argument("--out", default="outputs/index.json")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    seg = FixedWindowSegmenter(seconds=a.seconds) if a.segmenter == "fixed" else make_segmenter(a.segmenter, cfg)
    titler = TfidfTitleGenerator()
    index = {}
    for path in a.transcripts:
        if Path(path).name.startswith("_"):
            continue
        t = Transcript(**json.loads(Path(path).read_text()))
        segs = segment_transcript(seg, t)
        for s, title in zip(segs, titler.generate([s.text for s in segs])):
            s.title = title
        index[t.lecture_id] = [s.model_dump() for s in segs]
        print(f"{t.lecture_id}: {len(t.sentences)} sentences -> {len(segs)} segments ({a.segmenter})")
    write_json(a.out, index)
    print("index ->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
