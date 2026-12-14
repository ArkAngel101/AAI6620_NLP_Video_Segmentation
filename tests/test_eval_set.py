
import pytest
import yaml

from lecture_navigator.data.eval_set import (
    check_licenses,
    import_queries_csv,
    load_manifest,
    make_peer_sheet,
    peer_agreement,
    split_queries,
    validate_queries,
    write_split,
)
from lecture_navigator.utils.io import read_csv, write_csv, write_jsonl

LECS = [
    {"lecture_id": f"L{i}", "lecturer": "X", "video_url": "https://youtu.be/abc", "download_url": "https://x/y.mp4",
     "license": "CC BY-NC-SA 4.0", "license_evidence_url": "https://ocw.mit.edu/x", "license_checked_by": "AT",
     "license_checked_on": "2026-11-02"} for i in range(4)
]


def queries(n=60):
    return [{"query_id": f"q{k:02d}", "lecture_id": f"L{k % 4}", "query": f"how does topic number {k} work in practice",
             "answer_start": 60.0 * (k % 10), "answer_end": 60.0 * (k % 10) + 45} for k in range(n)]


def test_manifest_and_license_audit(tmp_path):
    bad = dict(LECS[0], lecture_id="Lbad", license="All rights reserved")
    nd = dict(LECS[0], lecture_id="Lnd", license="CC BY-NC-ND 4.0")
    p = tmp_path / "lectures.yaml"
    p.write_text(yaml.safe_dump({"lectures": LECS + [bad, nd]}))
    lecs = load_manifest(p)
    rows, ok = check_licenses(lecs)
    status = {r["lecture_id"]: r["status"] for r in rows}
    assert not ok and status["L0"] == "PASS" and status["Lbad"] == "FAIL" and status["Lnd"] == "FAIL"
    p.write_text(yaml.safe_dump({"lectures": LECS + [LECS[0]]}))
    with pytest.raises(ValueError):
        load_manifest(p)


def test_import_csv_and_validate(tmp_path, lecture):
    write_csv(tmp_path / "q.csv", [
        {"query_id": "q1", "lecture_id": "L1", "query": "how are eigenvectors of a matrix found", "answer_start": "2:00", "answer_end": "2:55"},
        {"query_id": "q2", "lecture_id": "L1", "query": "bayes", "answer_start": "3:00", "answer_end": "3:05"},
        {"query_id": "q2", "lecture_id": "LX", "query": "x y z w", "answer_start": "5", "answer_end": "4"},
    ])
    rows = import_queries_csv(tmp_path / "q.csv", tmp_path / "q.jsonl")
    assert rows[0]["answer_start"] == 120.0
    errors, warnings, stats = validate_queries(rows, {"L1": lecture})
    assert any("duplicate query_id" in e for e in errors)
    assert any("unknown lecture_id" in e for e in errors)
    assert any("answer_start < answer_end" in e for e in errors)
    assert any("very short query" in w for w in warnings)
    assert stats[0]["lexical_overlap"] > 0


def test_validate_rejects_unknown_query_type(lecture):
    base = {"lecture_id": "L1", "query": "how are eigenvectors of a matrix found", "answer_start": 120, "answer_end": 175}
    rows = [{**base, "query_id": "q1", "query_type": "paraphrase"},
            {**base, "query_id": "q2", "query_type": "Paraphrase "},
            {**base, "query_id": "q3", "query_type": ""}]
    errors, _, stats = validate_queries(rows, {"L1": lecture})
    assert [e for e in errors if "query_type" in e] == [e for e in errors if e.startswith("q2:")]
    assert len([e for e in errors if "query_type" in e]) == 1
    assert [s["query_type"] for s in stats] == ["paraphrase", "Paraphrase", ""]


def test_split_is_stratified_and_guarded(tmp_path):
    dev, test = split_queries(queries(60), 20)
    assert len(dev) == 20 and len(test) == 40
    assert {r["lecture_id"] for r in dev} == {"L0", "L1", "L2", "L3"}
    assert not ({r["query_id"] for r in dev} & {r["query_id"] for r in test})
    write_jsonl(tmp_path / "all.jsonl", queries(60))
    write_split(tmp_path / "all.jsonl", tmp_path)
    with pytest.raises(FileExistsError):
        write_split(tmp_path / "all.jsonl", tmp_path)
    assert split_queries(queries(60), 20) == (dev, test)  # deterministic


def test_peer_sheet_hides_answers_and_agreement(tmp_path, lecture):
    rows = queries(60)
    lecs = load_manifest_from(tmp_path)
    sheet = make_peer_sheet(rows, lecs, tmp_path / "peer.csv", n=15)
    assert len(sheet) == 15 and all(r["answer_start"] == "" for r in sheet)
    assert len({r["lecture_id"] for r in sheet}) == 4
    orig = {r["query_id"]: r for r in rows}
    filled = [{**r, "answer_start": str(orig[r["query_id"]]["answer_start"] + 5), "answer_end": str(orig[r["query_id"]]["answer_end"] + 5)} for r in read_csv(tmp_path / "peer.csv")]
    write_csv(tmp_path / "peer_answers.csv", filled)
    rep = peer_agreement(rows, tmp_path / "peer_answers.csv")
    assert rep["queries"] == 15 and rep["cohens_kappa_binned"] > 0.7 and rep["rule_agreement"]["estimate"] == 1.0


def load_manifest_from(tmp_path):
    p = tmp_path / "lectures.yaml"
    p.write_text(yaml.safe_dump({"lectures": LECS}))
    return load_manifest(p)


def test_license_canonicalisation_ignores_qualifiers():
    from lecture_navigator.data.eval_set import _canon_license

    canon = _canon_license("CC BY-NC-SA 4.0")
    for s in ["CC BY-NC-SA 4.0 International", "Creative Commons BY-NC-SA 4.0 International License", "cc by-nc-sa 3.0 unported"]:
        assert _canon_license(s) == canon
    assert _canon_license("CC BY-ND 4.0 International") != canon
    assert _canon_license("CC0 1.0 Universal") == "CC0" != _canon_license("CC BY 4.0")
