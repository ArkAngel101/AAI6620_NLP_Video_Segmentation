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


def test_labels_from_markers_rejects_small_mismatch():
    # regression: a 1-sentence difference used to pass the 1% tolerance and shift later boundaries
    sents = [f"sentence number {i} here" for i in range(160)]
    body = lambda a, b: " ".join(sents[a:b])  # noqa: E731
    marked = "".join(f"[CSTART] T{k} [CEND] {body(40 * k, 40 * k + 40)} " for k in range(4))
    assert labels_from_markers(sents, marked) is not None
    missing_one = marked.replace(sents[5] + " ", "", 1)
    assert labels_from_markers(sents, missing_one) is None


def test_undetermined_convention_fails_loudly_only_when_needed():
    sents = ["a b", "c d", "e f", "g h"]
    raw = {"video_id": "v", "text": sents, "targets": "0100"}
    with pytest.raises(ValueError, match="label-convention"):
        normalize_record(raw, "ref", None)


@pytest.mark.parametrize("stride", [10, 7])
def test_window_start_boundaries_survive_stitching(stride):
    from lecture_navigator.data.ytseg import YTSegVideo

    labels = [0] * 23
    for b in (0, 10, 14):
        labels[b] = 1
    v = YTSegVideo(video_id="v", sentences=[f"s{i}" for i in range(23)], labels=labels)
    ws = window_video(v, 10, stride)
    assert all(len(w["sentences"]) == 10 for w in ws) and ws[-1]["offset"] == 13  # no short tail
    # pretend the model predicts the true labels except the artificial labels[0] of each window
    preds = [(w["offset"], [float(v.labels[w["offset"] + j]) for j in range(10)]) for w in ws]
    p = stitch_window_probs(preds, 23)
    assert [i for i, x in enumerate(p) if x > 0.5] == [0, 10, 14]


def test_parquet_reads_one_config_only(tmp_path):
    from lecture_navigator.data.ytseg import _one_parquet_config

    a = [tmp_path / "text" / "test-00000.parquet", tmp_path / "audio" / "test-00000.parquet"]
    assert _one_parquet_config(a) == [a[0]]
    b = [tmp_path / "x" / "test-0.parquet", tmp_path / "y" / "test-0.parquet"]
    with pytest.raises(ValueError):
        _one_parquet_config(b)
    assert _one_parquet_config(b[:1]) == b[:1]


def test_prepare_stage_manifest_keeps_earlier_runs(tmp_path, raw_videos, run_stages):
    src = tmp_path / "raw"
    src.mkdir()
    for split in ("train", "test"):
        (src / f"yt_seg.{split}.json").write_text("\n".join(json.dumps(r) for r in raw_videos))
    out = tmp_path / "processed"
    data = {"source": str(src), "splits": {"train": ["ref"], "test": ["ref"]}}
    assert run_stages({"run": ["prepare"], "paths": {"processed": str(out)}, "data": data}) == 0
    assert run_stages({"run": ["prepare"], "paths": {"processed": str(out)}, "data": {**data, "splits": {"test": ["ref", "wt"]}}}) == 0
    m = json.loads((out / "manifest.json").read_text())
    assert [s["split"] for s in m["splits"]] == ["train", "test"]  # train survived the second run
    assert set(m["splits"][1]["variants"]) == {"ref", "wt"}
    assert len(m["runs"]) == 2 and m["data"]["splits"] == {"test": ["ref", "wt"]}
    assert set(m["sha1"]) == {str(out / f) for f in ("ytseg_train.jsonl", "ytseg_test.jsonl", "ytseg_test_wt.jsonl")}
