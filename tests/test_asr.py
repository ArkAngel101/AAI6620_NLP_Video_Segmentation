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
    assert [x.text for x in s] == ["Dr. Smith uses 3. 5 units.", "Next topic is hashing", "after pause here now"]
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
