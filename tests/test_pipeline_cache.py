"""Regression test for the pipeline's retriever cache (needs torch only because pipeline.py
imports the T5 title generator at module load)."""

import pytest

pytest.importorskip("torch")

from lecture_navigator.pipeline import LectureNavigator  # noqa: E402
from lecture_navigator.schemas import Segment  # noqa: E402


def seg(lid, text):
    return Segment(segment_id=f"{lid}:0", lecture_id=lid, start=0, end=1, sent_start=0, sent_end=1, text=text)


def test_global_search_sees_lectures_added_later():
    nav = LectureNavigator({"retrieval": {"default_method": "bm25"}})
    nav.add_segments("a", [seg("a", "sorting arrays quickly"), ])
    nav.add_segments("b", [seg("b", "hash tables and buckets")])
    nav.search("eigenvalue", top_k=5)  # builds the "*" index over a, b
    nav.add_segments("c", [seg("c", "eigenvalue eigenvector matrix")])
    res = nav.search("eigenvalue", top_k=5)
    assert res.results[0].segment.lecture_id == "c"
