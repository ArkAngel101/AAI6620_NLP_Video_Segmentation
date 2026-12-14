import math
import random

import numpy as np
import pytest

from lecture_navigator.evaluation.agreement import agreement_report, fmt_time, parse_time, temporal_iou
from lecture_navigator.evaluation.retrieval import (
    Query,
    compare_to_baseline,
    evaluate_retrieval,
    is_hit,
    oracle_segment_ceiling,
    summarize,
)
from lecture_navigator.evaluation.segmentation import (
    boundary_counts,
    evaluate_segmenter,
    labels_to_starts,
    pk,
    starts_to_labels,
    windowdiff,
)
from lecture_navigator.evaluation.stats import bootstrap_ci, cohens_kappa, holm_bonferroni, paired_bootstrap
from lecture_navigator.evaluation.tables import to_markdown, write_table
from lecture_navigator.evaluation.titles import make_rating_sheet, rouge_l, rouge_l_fallback, score_rating_sheets
from lecture_navigator.retrieval.bm25 import BM25Retriever
from lecture_navigator.segmentation.baselines import FixedWindowSegmenter
from tests.conftest import make_segments


# ---------------- segmentation metrics ----------------
def test_perfect_and_degenerate_segmentations():
    ref = [0, 10, 20, 30]
    assert pk(ref, ref, 40) == 0 and windowdiff(ref, ref, 40) == 0
    assert pk(ref, [0], 40) > 0.3 and windowdiff(ref, [0], 40) > 0.3


def test_boundary_counts_strict_and_tolerant():
    assert boundary_counts([0, 10, 20], [0, 11, 20, 25]) == (1, 2, 1)
    assert boundary_counts([0, 10, 20], [0, 11, 20, 25], tolerance=1) == (2, 1, 0)
    # one-to-one: two hyps near one ref -> only one TP
    assert boundary_counts([0, 10], [0, 9, 11], tolerance=1) == (1, 1, 0)


def _masses(starts, n):
    s = sorted(set(starts) | {0}) + [n]
    return [b - a for a, b in zip(s, s[1:])]


def test_pk_windowdiff_match_segeval():
    segeval = pytest.importorskip("segeval")
    rng = random.Random(0)
    for _ in range(40):
        n = rng.randint(30, 120)
        ref = [0] + sorted(rng.sample(range(1, n), rng.randint(1, 6)))
        hyp = [0] + sorted(rng.sample(range(1, n), rng.randint(0, 8)))
        k = 4
        ours_pk, ours_wd = pk(ref, hyp, n, k), windowdiff(ref, hyp, n, k)
        ref_pk = float(segeval.pk(_masses(hyp, n), _masses(ref, n), window_size=k))
        ref_wd = float(segeval.window_diff(_masses(hyp, n), _masses(ref, n), window_size=k))
        assert ours_pk == pytest.approx(ref_pk, abs=1e-9)
        assert ours_wd == pytest.approx(ref_wd, abs=1e-9)


def test_label_roundtrip():
    assert labels_to_starts(starts_to_labels([0, 3, 7], 9)) == [0, 3, 7]


def test_evaluate_segmenter_and_aggregate():
    docs = [(f"d{i}", ["s"] * 40, starts_to_labels([0, 10, 20, 30], 40)) for i in range(5)]
    agg, per = evaluate_segmenter(FixedWindowSegmenter(10), docs, n_boot=200)
    assert agg["f1"].estimate == 1.0 and agg["pk"].estimate == 0.0 and len(per) == 5
    agg2, _ = evaluate_segmenter(FixedWindowSegmenter(13), docs, n_boot=200)
    assert agg2["f1"].estimate < 1.0 and agg2["windowdiff"].estimate > 0
    assert agg2["f1_tol2"].estimate >= agg2["f1"].estimate


# ---------------- stats ----------------
def test_bootstrap_ci_contains_mean_and_is_deterministic():
    x = np.random.default_rng(1).normal(0.5, 0.1, 200)
    a, b = bootstrap_ci(x, seed=3), bootstrap_ci(x, seed=3)
    assert a.low < x.mean() < a.high and a == b
    assert math.isnan(bootstrap_ci([]).estimate)


def test_paired_bootstrap_detects_difference():
    rng = np.random.default_rng(0)
    base = rng.random(60)
    better = base + 0.2
    res = paired_bootstrap(better, base)
    assert res.mean_diff == pytest.approx(0.2) and res.p_value < 0.01 and res.wins == 60
    same = paired_bootstrap(base, base)
    assert same.p_value == 1.0


def test_kappa_matches_sklearn():
    from sklearn.metrics import cohen_kappa_score
    rng = random.Random(0)
    a = [rng.choice("xyz") for _ in range(200)]
    b = [x if rng.random() < 0.7 else rng.choice("xyz") for x in a]
    assert cohens_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))


def test_holm():
    out = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03})
    assert out["a"]["reject"] and not out["b"]["reject"] and out["a"]["p_holm"] == pytest.approx(0.03)


# ---------------- retrieval ----------------
def test_hit_rule_matches_proposal_figure3():
    # labelled answer 312-368 s, +/-15 s tolerance
    assert is_hit(305, 312, 368) and is_hit(378, 312, 368) and not is_hit(450, 312, 368)
    assert is_hit(297, 312, 368) and not is_hit(296.9, 312, 368)


def test_evaluate_retrieval_end_to_end(lecture):
    segs = {"L1": make_segments(lecture, [0, 12, 24, 36])}
    qs = [
        Query("q1", "L1", "eigenvalue of a matrix", 120.0, 175.0),   # topic 3 starts at 120 s
        Query("q2", "L1", "posterior likelihood", 180.0, 235.0),     # topic 4 starts at 180 s
        Query("q3", "L1", "zebra", 60.0, 100.0),                       # unanswerable lexically
    ]
    def factory(lid):
        r = BM25Retriever()
        r.index(segs[lid])
        return r
    rows = evaluate_retrieval("bm25", factory, qs, top_k=4)
    assert rows[0].first_hit_rank == 1 and rows[1].first_hit_rank == 1
    s = summarize(rows, n_boot=500)
    assert s["hit@1"].estimate == pytest.approx(2 / 3)
    assert oracle_segment_ceiling(segs, qs) == 1.0
    # fixed 15-sentence windows start at 0, 75, 150, 225 s -> q1's answer (120-175) can still hit at 150? no: 150 within [105, 190]
    coarse = {"L1": make_segments(lecture, [0, 15, 30, 45])}
    assert oracle_segment_ceiling(coarse, qs[:2]) == 1.0
    cmp = compare_to_baseline({"bm25": rows, "copy": rows}, baseline="bm25")
    assert cmp["copy"]["mean_diff"] == 0


# ---------------- agreement ----------------
def test_time_parsing():
    assert parse_time("2:03") == 123 and parse_time("1:02:03") == 3723 and parse_time("12.5") == 12.5
    assert fmt_time(3723) == "1:02:03" and fmt_time(65) == "1:05"


def test_agreement_report():
    pairs = [
        {"query_id": "q1", "lecture_id": "L", "a_start": 100, "a_end": 160, "b_start": 105, "b_end": 170},
        {"query_id": "q2", "lecture_id": "L", "a_start": 400, "a_end": 460, "b_start": 900, "b_end": 950},
    ]
    rep = agreement_report(pairs, {"L": 1200})
    assert rep["per_query"][0]["rule_agree"] and not rep["per_query"][1]["rule_agree"]
    assert 0 < rep["cohens_kappa_binned"] < 1
    assert temporal_iou((0, 10), (5, 15)) == pytest.approx(1 / 3)


# ---------------- titles ----------------
def test_rouge_fallback_close_to_rouge_score():
    preds = ["gradient descent update rule", "Introduction", "eigenvalues of symmetric matrices"]
    refs = ["The gradient descent rule", "Intro and overview", "Symmetric matrices and their eigenvalues"]
    official = rouge_l(preds, refs)
    ours = [rouge_l_fallback(p, r) for p, r in zip(preds, refs)]
    assert np.allclose(official, ours, atol=0.05)


def test_rating_sheet_blinded_roundtrip():
    items = [{"id": f"i{k}", "text": "segment text " * 10, "reference": f"ref {k}", "t5": f"t5 {k}", "tfidf": f"tf {k}"} for k in range(40)]
    sheet, key = make_rating_sheet(items, ["t5", "tfidf"], n=30)
    assert len(sheet) == 90 and "system" not in sheet[0]
    r1 = [{**row, "rating_1to3": "3"} for row in sheet]
    r2 = [{**row, "rating_1to3": "3" if i % 5 else "2"} for i, row in enumerate(sheet)]
    out = score_rating_sheets([r1, r2], key)
    assert set(out) >= {"t5", "tfidf", "reference", "_agreement"}


# ---------------- tables ----------------
def test_tables(tmp_path):
    from lecture_navigator.evaluation.stats import CI
    rows = [{"system": "a", "mrr": CI(0.5, 0.4, 0.6, 40), "pk": 0.3}, {"system": "b", "mrr": CI(0.6, 0.5, 0.7, 40), "pk": 0.2}]
    md = to_markdown(rows, ["mrr", "pk"])
    assert "**0.600 [0.500, 0.700]**" in md and "**0.200**" in md
    write_table(tmp_path / "t", rows, ["mrr", "pk"], caption="x")
    assert (tmp_path / "t.csv").read_text().startswith("system,mrr,mrr_low,mrr_high,pk")
    assert r"\textbf" in (tmp_path / "t.tex").read_text()


def test_bm25_gets_no_credit_for_unmatched_query(lecture):
    # regression: zero-score segments used to pad the ranking in lecture order and score hits
    segs = {"L1": make_segments(lecture, [0, 12, 24, 36])}
    q = Query("q3", "L1", "zebra", 60.0, 100.0)

    def factory(lid):
        r = BM25Retriever()
        r.index(segs[lid])
        return r

    (row,) = evaluate_retrieval("bm25", factory, [q], top_k=4)
    assert row.n_results == 0 and row.rr == 0.0 and row.hits["hit@3"] == 0.0


def test_rating_ci_averages_raters_per_candidate():
    from lecture_navigator.evaluation.titles import score_rating_sheets

    key = [{"candidate_id": f"c{i}", "system": "t5"} for i in range(4)]
    r1 = [{"candidate_id": f"c{i}", "rating_1to3": "3"} for i in range(4)]
    r2 = [{"candidate_id": f"c{i}", "rating_1to3": "1"} for i in range(4)]
    out = score_rating_sheets([r1, r2], key, n_boot=200)
    # 4 items (not 8 pooled ratings), each averaging to 2.0 -> zero-width CI around 2
    assert out["t5"]["n"] == 4 and out["t5"]["estimate"] == pytest.approx(2.0) and out["t5"]["low"] == pytest.approx(2.0)


def test_collect_stage_with_agreement_file(tmp_path, run_stages):
    # regression: the agreement JSON used to overwrite the parsed CLI args -> AttributeError
    import json as _json

    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "query_agreement.json").write_text(_json.dumps({
        "cohens_kappa_binned": 0.7, "kappa_band": "substantial", "mean_iou": {"estimate": 0.6}, "bin_sec": 5.0,
        "rule_agreement": {"estimate": 0.9}, "queries": 15}))
    cfg = {"run": ["collect"], "out_dir": str(tmp_path / "results"),
           "paths": {"eda": str(tmp_path / "eda" / "ytseg_eda.json"), "report_tables": str(tmp_path / "tables.md")}}
    assert run_stages(cfg) == 0
    assert "κ (5 s bins) = 0.70" in (tmp_path / "tables.md").read_text()


def test_bertscore_scores_empty_titles_zero(monkeypatch):
    import sys
    import types

    from lecture_navigator.evaluation.titles import bertscore

    seen = {}

    def fake_score(cands, refs, **kw):  # bert_score crashes on "" under transformers 5
        assert all(c.strip() for c in cands)
        seen["n"] = len(cands)
        return None, None, [0.5] * len(cands)

    monkeypatch.setitem(sys.modules, "bert_score", types.SimpleNamespace(score=fake_score))
    assert bertscore(["a title", "", "x"], ["ref", "ref", "ref"]) == [0.5, 0.0, 0.5]
    assert seen["n"] == 2


def test_titles_stage_scoring_ratings_stops_there(tmp_path, run_stages):
    # regression: scoring rater sheets fell through to a full title evaluation (+ a test-ledger entry)
    from lecture_navigator.utils.io import write_csv

    out = tmp_path / "results"
    write_csv(out / "titles_rating_key.csv", [{"candidate_id": f"c{i}", "item_id": f"t{i}", "system": "tfidf"} for i in range(3)])
    write_csv(tmp_path / "r1.csv", [{"candidate_id": f"c{i}", "rating_1to3": "2"} for i in range(3)])
    cfg = {"run": ["titles"], "out_dir": str(out), "paths": {"processed": str(tmp_path / "nothing_here")},
           "titles": {"rating_files": [str(tmp_path / "r1.csv")], "splits": ["test"]}}
    assert run_stages(cfg) == 0
    assert (out / "titles_manual_ratings.json").exists()
    assert not (out / "test_ledger.jsonl").exists() and not (out / "titles_test.json").exists()


def test_titles_stage_stops_before_test_when_bertscore_missing(tmp_path, run_stages, monkeypatch):
    # regression: a missing bert-score crashed the stage AFTER it had logged a test-split use
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None if name == "bert_score" else real(name, *a, **k))
    out = tmp_path / "results"
    cfg = {"run": ["titles"], "out_dir": str(out), "paths": {"processed": str(tmp_path)},
           "titles": {"bertscore": True, "rating_sheet": False, "rating_files": [], "splits": ["test"]}}
    assert run_stages(cfg) == 1
    assert not (out / "test_ledger.jsonl").exists()


def test_error_analysis_rerun_keeps_manual_labels(tmp_path, run_stages, lecture):
    from lecture_navigator.utils.io import read_csv, write_csv, write_json, write_jsonl

    out, tdir = tmp_path / "results", tmp_path / "transcripts"
    write_json(tdir / "L1.json", lecture.model_dump())
    write_jsonl(tmp_path / "dev.jsonl", [
        {"query_id": "q1", "lecture_id": "L1", "query": "how is the gradient step computed", "answer_start": 0, "answer_end": 20},
        {"query_id": "q2", "lecture_id": "L1", "query": "what does bayes rule say", "answer_start": 180, "answer_end": 200}])
    write_json(out / "retrieval_dev.json", {"systems": {"sys": {"segmenter": "none", "metrics": {"mrr": {"estimate": 0.5}}}}})

    def per_query(q1_top1, q2_hit):
        write_csv(out / "retrieval_dev_per_query.csv", [
            {"system": "sys", "query_id": "q1", "hit@1": 0.0, "top1_start": q1_top1, "first_hit_rank": 3},
            {"system": "sys", "query_id": "q2", "hit@1": q2_hit, "top1_start": 100.0, "first_hit_rank": 2}])

    cfg = {"run": ["error_analysis"], "out_dir": str(out),
           "paths": {"queries_dev": str(tmp_path / "dev.jsonl"), "transcripts": str(tdir)},
           "error_analysis": {"split": "dev", "system": None}}
    csv_path = out / "error_analysis_dev.csv"

    per_query(150.0, 0.0)
    assert run_stages(cfg) == 0
    rows = read_csv(csv_path)
    assert [r["manual_category"] for r in rows] == ["", ""]
    for r in rows:
        r["manual_category"] = "ranking"
    write_csv(csv_path, rows)

    assert run_stages(cfg) == 0  # same top-1s: both labels survive and are counted
    assert [r["manual_category"] for r in read_csv(csv_path)] == ["ranking", "ranking"]
    assert "2 labelled by hand" in (out / "error_analysis_dev.md").read_text()

    per_query(120.0, 0.0)  # q1's top-1 moved: its label no longer describes the miss
    assert run_stages(cfg) == 0
    assert {r["query_id"]: r["manual_category"] for r in read_csv(csv_path)} == {"q1": "", "q2": "ranking"}


def test_profile_sets_stages_and_merges_overrides(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("run_script_profiles", root / "scripts" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    seen = []
    monkeypatch.setattr(mod, "STAGES", {"a": lambda cfg: seen.append(("a", cfg["retrieval"])) or 0,
                                        "b": lambda cfg: seen.append(("b", "profiles" in cfg)) or 0})
    cfg = {"run": [], "log_level": "INFO", "retrieval": {"split": "dev", "top_k": 10},
           "profiles": {"p": {"run": ["a", "b"], "retrieval": {"split": "test"}}}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))

    assert mod.main(["--config", str(tmp_path / "c.yaml")]) == 0 and seen == []  # no profile: config's run: []
    assert mod.main(["--config", str(tmp_path / "c.yaml"), "--profile", "p"]) == 0
    assert seen == [("a", {"split": "test", "top_k": 10}), ("b", False)]  # merged into the section, not replacing it
    with pytest.raises(SystemExit, match="unknown profile"):
        mod.main(["--config", str(tmp_path / "c.yaml"), "--profile", "nope"])


def test_every_profile_in_eval_config_names_real_stages():
    import importlib.util
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("run_script_profiles2", root / "scripts" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = yaml.safe_load((root / "configs" / "eval.yaml").read_text())
    assert cfg["run"] == [] and cfg["profiles"]
    for name, prof in cfg["profiles"].items():
        assert prof["run"] and set(prof["run"]) <= set(mod.STAGES), name
        assert all(k in cfg for k in prof if k != "run"), name  # overrides target existing sections


def test_plugin_server_serves_byte_ranges_uncached_and_mounts_api_prefix(tmp_path):
    import importlib.util
    from pathlib import Path

    from fastapi.testclient import TestClient

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("serve_plugin", root / "scripts" / "serve_plugin.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    (tmp_path / "plugin").mkdir()
    (tmp_path / "plugin" / "index.html").write_text("<html>page</html>")
    (tmp_path / "v.mp4").write_bytes(bytes(range(256)) * 4)

    client = TestClient(mod.build_app(str(tmp_path), api=False))
    r = client.get("/plugin/?config=x.json")  # directory -> index.html, query string ignored
    assert r.status_code == 200 and "page" in r.text and r.headers["cache-control"] == "no-store"
    r = client.get("/v.mp4", headers={"Range": "bytes=10-19"})  # video seeking needs 206 + Content-Range
    assert r.status_code == 206 and r.content == bytes(range(10, 20)) and r.headers["content-range"] == "bytes 10-19/1024"

    app = mod.build_app(str(tmp_path), api=True, api_prefix="/api")  # lifespan not entered: index is not loaded
    assert [getattr(rt, "path", None) for rt in app.routes][-2:] == ["/api", ""]
