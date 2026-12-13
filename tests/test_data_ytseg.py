import json

import pytest

from lecture_navigator.data.eda import describe, recommendations, run_eda
from lecture_navigator.data.ytseg import (
    binary_to_start_labels,
    detect_convention,
    labels_from_markers,
    load_videos,
    normalize_record,
    parse_binary,
    prepare_split,
    resolve_convention,
    stitch_window_probs,
    window_video,
)
from lecture_navigator.segmentation.gaps import read_jsonl
from tests.conftest import make_raw_video


def _gold(sizes):
    out = []
    for n in sizes:
        out += [1] + [0] * (n - 1)
    return out


def test_parse_binary_variants():
    assert parse_binary("|=0010") == [0, 0, 1, 0]
    assert parse_binary("0010") == [0, 0, 1, 0]
    assert parse_binary([0, 1]) == [0, 1]
    with pytest.raises(ValueError):
        parse_binary("01x")


@pytest.mark.parametrize("conv", ["start", "end"])
def test_binary_to_start_labels_roundtrip(conv):
    sizes = [3, 4, 2]
    raw = make_raw_video("v", sizes, convention=conv)
    labels = binary_to_start_labels(parse_binary(raw["target_binary_ref"]), conv)
    assert labels == _gold(sizes)


def test_labels_from_markers_recovers_chapters():
    sizes = [5, 7, 3, 9]
    raw = make_raw_video("v", sizes)
    assert labels_from_markers(raw["text_ref"], raw["target_text_ref"]) == _gold(sizes)


def test_labels_from_markers_rejects_mismatched_text():
    raw = make_raw_video("v", [3, 3])
    assert labels_from_markers(["completely different text"] * 6, raw["target_text_ref"]) is None


@pytest.mark.parametrize("conv", ["start", "end"])
def test_resolve_convention_uses_markers(conv):
    raws = [make_raw_video(f"v{i}", [4, 5, 6], convention=conv, seed=i) for i in range(6)]
    chosen, report = resolve_convention(raws)
    assert chosen == conv
    assert report["agreement"][conv] == 1.0


def test_detect_convention_heuristic():
    end = [[0, 0, 1, 0, 0, 1], [0, 1, 0, 1]]
    start = [[1, 0, 0, 1, 0, 0], [1, 0, 1, 0]]
    assert detect_convention(end, [2, 2]) == "end"
    assert detect_convention(start, [2, 2]) == "start"
    with pytest.raises(ValueError):
        detect_convention([[0, 1, 0, 0]], [2])


def test_old_schema_requires_and_uses_convention():
    raw = make_raw_video("v", [3, 4], old_schema=True)
    with pytest.raises(ValueError):
        normalize_record(raw, "ref", None)
    v = normalize_record(raw, "ref", "end")
    assert v.labels == _gold([3, 4]) and v.label_source == "binary:end"


def test_prepare_split_contract(tmp_path, raw_videos):
    src = tmp_path / "raw" / "yt_seg.test.json"
    src.parent.mkdir()
    src.write_text("\n".join(json.dumps(r) for r in raw_videos))
    rep = prepare_split(src, "test", tmp_path / "out", variants=("ref", "wt"))
    rows = read_jsonl(tmp_path / "out" / "ytseg_test.jsonl")
    assert len(rows) == len(raw_videos)
    for r in rows:  # Bijay's BoundaryDataset contract (docs/interfaces.md)
        assert len(r["sentences"]) == len(r["labels"]) and r["labels"][0] == 1
        assert sum(r["labels"]) == len(r["chapter_titles"])
    titles = read_jsonl(tmp_path / "out" / "ytseg_titles_test.jsonl")
    assert len(titles) == sum(len(r["chapter_titles"]) for r in raw_videos)
    assert all(t["text"] and t["title"] for t in titles)
    assert (tmp_path / "out" / "ytseg_test_wt.jsonl").exists()
    assert rep["variants"]["ref"]["label_sources"] == {"markers": len(raw_videos)}


def test_window_and_stitch(raw_videos):
    v = normalize_record(raw_videos[0], "ref", "end")
    n = len(v.sentences)
    wins = window_video(v, size=10, stride=5)
    assert wins[0]["offset"] == 0 and wins[-1]["offset"] + len(wins[-1]["sentences"]) == n
    assert all(w["labels"][0] == 1 for w in wins)
    # stitching per-window copies of the true labels reproduces them (except artefacts at 0)
    probs = stitch_window_probs([(w["offset"], [float(x) for x in v.labels[w["offset"]:w["offset"] + len(w["sentences"])]]) for w in wins], n)
    assert [round(p) for p in probs] == v.labels


def test_eda(tmp_path, raw_videos):
    src = tmp_path / "yt_seg.train.json"
    src.write_text(json.dumps(raw_videos))  # JSON-array file is also accepted
    prepare_split(src, "train", tmp_path)
    vids = load_videos(tmp_path / "ytseg_train.jsonl")
    st = describe(vids)
    assert st["videos"] == len(raw_videos)
    assert 0 < st["boundary_rate"] < 0.5
    rec = recommendations(st)
    assert 6 <= rec["fixed_window_sentences"] <= 14
    res = run_eda(tmp_path, tmp_path / "eda", splits=("train",), make_plots=True)
    assert (tmp_path / "eda" / "ytseg_eda.md").exists()
    assert res["recommendations"]["fixed_window_sentences"] == rec["fixed_window_sentences"]
