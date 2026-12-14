import json
import random

import pytest

from lecture_navigator.asr.noise import project_chapters, read_reference_transcript, run_degradation, title_queries
from lecture_navigator.asr.sentences import Word, words_to_sentences
from lecture_navigator.asr.wer import edit_distance, normalize_for_wer, wer
from lecture_navigator.data.ytseg import load_videos, prepare_split
from lecture_navigator.retrieval.bm25 import BM25Retriever
from lecture_navigator.segmentation.baselines import FixedWindowSegmenter, TextTilingSegmenter


def W(text, t, d=0.3):
    return Word(text, t, t + d)


def test_words_to_sentences_punctuation_abbrev_and_pause():
    words = [W(" Dr.", 0), W(" Smith", 0.4), W(" uses", 0.8), W(" 3.", 1.2), W("5", 1.3), W(" units.", 1.6),
             W(" Next", 2.0), W(" topic", 2.4), W(" is", 2.8), W(" hashing", 3.2),
             W(" after", 6.0), W(" pause", 6.4), W(" here", 6.8), W(" now", 7.2)]
    s = words_to_sentences(words, pause_split=1.5, min_words=4)
    assert [x.text for x in s] == ["Dr. Smith uses 3.5 units.", "Next topic is hashing", "after pause here now"]
    assert s[1].start == 2.0 and s[1].end == pytest.approx(3.5)


def test_words_to_sentences_max_duration():
    words = [W(f" w{i}", i * 1.0) for i in range(100)]
    s = words_to_sentences(words, max_duration=30, pause_split=99)
    assert len(s) >= 3 and all(x.end - x.start <= 31 for x in s)


def test_wer_normalisation_and_values():
    assert normalize_for_wer("Um, it's 50% [Music] done!") == ["it", "s", "50", "percent", "done"] or \
           normalize_for_wer("Um, it's 50% [Music] done!") == ["its", "50", "percent", "done"]
    assert wer("the cat sat", "the cat sat").wer == 0
    assert wer("the cat sat on the mat", "the bat sat on mat").wer == pytest.approx(2 / 6)


def test_numpy_edit_distance_matches_jiwer():
    jiwer = pytest.importorskip("jiwer")
    rng = random.Random(0)
    vocab = "a b c d e f g h".split()
    for _ in range(50):
        r = [rng.choice(vocab) for _ in range(rng.randint(1, 60))]
        h = [rng.choice(vocab) for _ in range(rng.randint(0, 60))]
        exp = jiwer.process_words(" ".join(r), " ".join(h) or "zzz")
        if h:
            assert edit_distance(r, h) == exp.substitutions + exp.deletions + exp.insertions


def test_project_chapters():
    starts = [0, 5, 11, 20, 31, 40]
    assert project_chapters(starts, [0, 19, 39]) == [1, 0, 0, 1, 0, 1]


def test_reference_transcript_srt(tmp_path):
    p = tmp_path / "x.srt"
    p.write_text("1\n00:00:01,000 --> 00:00:02,000\nHello <i>world</i>\n\n2\n00:00:02,000 --> 00:00:03,000\nagain\n")
    assert read_reference_transcript(p) == "Hello world again"


def test_read_reference_transcript_ocw_pdf(tmp_path, monkeypatch):
    pypdf = pytest.importorskip("pypdf")
    pages = ["MITOCW | 16. Dijkstra\nPROFESSOR: Good morning. [LAUGHTER]\nthe issue of [? phrenology ?] and\n1",
             "STEVEN G.\nJOHNSON:\nSo we start.\nERIC GRIMSON: Yes."]

    class FakeReader:
        def __init__(self, _path):
            self.pages = [type("P", (), {"extract_text": lambda self, t=t: t})() for t in pages]

    monkeypatch.setattr(pypdf, "PdfReader", FakeReader)
    p = tmp_path / "ref.pdf"
    p.write_bytes(b"%PDF")
    assert read_reference_transcript(p) == "Good morning. the issue of phrenology and So we start. Yes."


def test_noise_experiment_on_synthetic(tmp_path, raw_videos):
    src = tmp_path / "yt_seg.test.json"
    src.write_text("\n".join(json.dumps(r) for r in raw_videos))
    prepare_split(src, "test", tmp_path, variants=("ref", "wt"))
    ref = load_videos(tmp_path / "ytseg_test.jsonl")
    asr = load_videos(tmp_path / "ytseg_test_wt.jsonl")
    assert any(title_queries(v) for v in ref)
    pairs = list(zip(ref, asr))
    out = run_degradation(
        pairs, {"fixed": FixedWindowSegmenter(8), "texttiling": TextTilingSegmenter(block_size=4, min_len=4)},
        retriever_factory=BM25Retriever, n_boot=200,
    )
    assert 0 < out["corpus_wer"] < 0.5
    assert set(out["segmentation"]) == {"fixed", "texttiling"}
    assert set(out["retrieval"]) == {"fixed", "texttiling", "gold"}
    assert out["retrieval"]["gold"]["queries"] > 0
    assert set(out["by_speaker_category"]) <= {"single", "single_weak", "multiple", "unknown"}


@pytest.mark.parametrize("text, expected", [
    ("The answer is no. Next we study hashing.", ["The answer is no.", "Next we study hashing."]),
    ("See item No. 5 for details.", ["See item No. 5 for details."]),
    ("lists, sets, etc. and more words here.", ["lists, sets, etc. and more words here."]),
    ("We moved to the U.S. last year and liked it.", ["We moved to the U.S. last year and liked it."]),
])
def test_sentence_ends_ambiguous_abbreviations(text, expected):
    words = [W(" " + t, i * 0.3) for i, t in enumerate(text.split())]
    assert [s.text for s in words_to_sentences(words, pause_split=99)] == expected


def test_decimal_tokens_rejoin_but_new_number_ends_sentence():
    a = words_to_sentences([W(" It", 0), W(" costs", 0.3), W(" 3.", 0.6), W("5", 0.9), W(" dollars.", 1.2)], pause_split=99)
    b = words_to_sentences([W(" In", 0), W(" 1995.", 0.3), W(" 2000", 0.6), W(" people", 0.9), W(" came.", 1.2)], pause_split=99)
    assert [s.text for s in a] == ["It costs 3.5 dollars."]
    assert [s.text for s in b] == ["In 1995.", "2000 people came."]


def test_project_chapters_never_merges_or_drops_chapters():
    # regression: close stamps merged, a stamp nearest sentence 0 was lost
    assert project_chapters([0, 10, 20, 30], [0, 9, 11, 25]) == [1, 1, 1, 1]
    assert project_chapters([0, 10, 20, 30], [0, 3, 25]) == [1, 1, 1, 0]
    assert sum(project_chapters([0, 10], [0, 5, 6, 7])) == 2  # out of sentences: extra chapters dropped


def test_asr_hypotheses_scored_on_reference_grid():
    from lecture_navigator.asr.noise import map_starts_to_ref
    from lecture_navigator.data.ytseg import YTSegVideo

    words = [f"w{i}" for i in range(400)]
    ref = YTSegVideo("v", [" ".join(words[i:i + 10]) for i in range(0, 400, 10)], [1] + [0] * 19 + [1] + [0] * 19)
    asr = YTSegVideo("v", [" ".join(words[i:i + 5]) for i in range(0, 400, 5)], [1] + [0] * 39 + [1] + [0] * 39)
    # same text split twice as finely: the gold boundary (asr sentence 40) is ref sentence 20
    assert map_starts_to_ref(ref, asr, [0, 40]) == [0, 20]
    # identical splits on identical text: perfect ref-grid score -> zero delta from splitting alone
    res = run_degradation([(ref, ref)], {"fixed": FixedWindowSegmenter(20)}, n_boot=50)
    assert res["segmentation"]["fixed"]["windowdiff"]["delta_asr_minus_ref"]["mean_diff"] == 0


def test_text_to_sentences_fallback_without_nltk(monkeypatch):
    import sys

    from lecture_navigator.asr.sentences import text_to_sentences

    monkeypatch.setitem(sys.modules, "nltk", None)  # force the rule-based fallback
    assert text_to_sentences("In 1995. 2000 people came.") == ["In 1995.", "2000 people came."]
    assert text_to_sentences("It costs 3.5 dollars. Then we left.") == ["It costs 3.5 dollars.", "Then we left."]
    assert text_to_sentences("She has a Ph.D. in physics. Next topic.") == ["She has a Ph.D. in physics.", "Next topic."]


def test_asr_noise_reports_empty_shared_subset(tmp_path, raw_videos, run_stages):
    src = tmp_path / "yt_seg.test.json"
    src.write_text("\n".join(json.dumps(r) for r in raw_videos))
    prepare_split(src, "test", tmp_path, variants=("ref", "wt"))
    # the wt file shares no video with the reference -> no common subset to compare
    wt = tmp_path / "ytseg_test_wt.jsonl"
    rows = [json.loads(line) for line in wt.read_text().splitlines()]
    wt.write_text("\n".join(json.dumps({**r, "video_id": "other_" + r["video_id"]}) for r in rows))
    cfg = {"run": ["asr_noise"], "paths": {"processed": str(tmp_path)}, "out_dir": str(tmp_path / "out"),
           "asr_noise": {"tasks": ["ytseg"], "variants": ["wt"], "segmenters": [], "n_boot": 50}}
    assert run_stages(cfg) == 1
