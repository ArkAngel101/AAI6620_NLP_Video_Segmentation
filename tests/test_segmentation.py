import numpy as np

from lecture_navigator.schemas import Sentence
from lecture_navigator.segmentation.gaps import make_gap_text
from lecture_navigator.segmentation.predict import pick_boundaries, sentences_to_segments


def test_make_gap_text_windows():
    s = [f"s{i}" for i in range(10)]
    assert make_gap_text(s, 5, 2, 2, "[SEP]") == "s3 s4 [SEP] s5 s6"
    assert make_gap_text(s, 1, 3, 3, "[SEP]") == "s0 [SEP] s1 s2 s3"  # clipped at start


def test_pick_boundaries_threshold_and_min_len():
    probs = np.zeros(40, dtype=np.float32)
    probs[0] = 1.0
    probs[12], probs[14], probs[30] = 0.9, 0.8, 0.7  # 14 is a weaker neighbour of 12
    assert pick_boundaries(probs, 0.5, min_len=10, local_window=5) == [0, 12, 30]
    probs[30] = 0.3
    assert pick_boundaries(probs, 0.5, min_len=10, local_window=5) == [0, 12]


def test_sentences_to_segments_cover_all():
    sents = [Sentence(text=f"t{i}", start=float(i), end=i + 0.9) for i in range(6)]
    segs = sentences_to_segments("L", sents, [0, 2, 5])
    assert [(s.sent_start, s.sent_end) for s in segs] == [(0, 2), (2, 5), (5, 6)]
    assert segs[1].start == 2.0 and segs[1].end == 4.9 and segs[1].text == "t2 t3 t4"
