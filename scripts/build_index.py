#!/usr/bin/env python
"""Segment + title a set of transcripts and save the segment index for the API.

Transcript JSON format: see docs/interfaces.md (schemas.Transcript).
Example:
    python scripts/build_index.py data/eval/transcripts/*.json --out outputs/index.json
"""

import argparse
import json

from lecture_navigator.pipeline import LectureNavigator
from lecture_navigator.schemas import Transcript

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("transcripts", nargs="+")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--out", default="outputs/index.json")
    ap.add_argument("--chapters-out", default="outputs/chapters.json")
    ap.add_argument("--no-titles", action="store_true")
    a = ap.parse_args()

    nav = LectureNavigator.from_config(a.config)
    for path in a.transcripts:
        with open(path) as f:
            t = Transcript(**json.load(f))
        segs = nav.process_lecture(t, generate_titles=not a.no_titles)
        print(f"{t.lecture_id}: {len(t.sentences)} sentences -> {len(segs)} segments")
    nav.save_index(a.out)
    print("saved", a.out)
    if nav.chapters:
        nav.save_chapters(a.chapters_out)
        print("saved", a.chapters_out)
