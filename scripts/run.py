#!/usr/bin/env python
"""Abhishek's experiment runner. Every setting lives in the config; the only other flag picks one of
the config's named ``profiles``.

    python scripts/run.py --config configs/eval.yaml --profile dev

Runs the stages listed in the config's ``run:`` key (or the profile's), in order, and stops at the first one that
fails. Stages: prepare, eda, eval_set, transcribe, segmentation, titles, retrieval, asr_noise,
error_analysis, baseline_index, user_test, collect (see configs/eval.yaml for each one's keys).
"""

from __future__ import annotations

import argparse
import difflib
import glob
import importlib.util
import itertools
import json
import logging
import platform
import random
import shutil
import statistics
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from lecture_navigator.data.ytseg import load_videos
from lecture_navigator.evaluation.factories import (
    RetrieverBank,
    add_titles,
    eda_recommendations,
    make_segmenter,
    resolve_segmenter_params,
    segment_transcript,
    tfidf_titler,
)
from lecture_navigator.evaluation.ledger import record_test_run
from lecture_navigator.evaluation.stats import bootstrap_ci, paired_bootstrap
from lecture_navigator.evaluation.tables import write_table
from lecture_navigator.utils.cli import checkpoint_exists
from lecture_navigator.utils.config import load_config
from lecture_navigator.utils.io import read_csv, read_json, read_jsonl, sha1_file, write_csv, write_json

log = logging.getLogger("run")


def _out(cfg) -> Path:
    return Path(cfg["out_dir"])


def _usable(name: str, cfg: dict) -> bool:
    """Bijay's learned segmenter is skipped (with a warning) until its checkpoint exists."""
    d = cfg["segmentation"]["methods"].get("learned", {}).get("model_dir", "")
    if name == "learned" and not checkpoint_exists(d):
        log.warning("skipping 'learned': no model at %s (Bijay's checkpoint not available yet)", d)
        return False
    return True


def _sample(items: list, n: int | None, seed: int) -> list:
    return random.Random(seed).sample(items, n) if n and n < len(items) else items


# ============================================================================================
# data
# ============================================================================================
def prepare(cfg) -> int:
    """YTSeg -> <processed>/ytseg_<split>[_<variant>].jsonl (+ titles) and manifest.json."""
    from lecture_navigator.data.ytseg import prepare_split

    d, out = cfg["data"], Path(cfg["paths"]["processed"])
    t0 = time.time()
    reports = [
        prepare_split(d["source"], split, out, variants=tuple(variants), label_convention=d["label_convention"],
                      max_videos=d["max_videos"], seed=cfg["seed"], window_size=d["window_size"],
                      window_stride=d["window_stride"], write_titles=d["titles"], streaming=d["streaming"])
        for split, variants in d["splits"].items()
    ]
    run = {"data": d, "python": sys.version.split()[0], "platform": platform.platform(), "seconds": round(time.time() - t0, 1)}
    write_json(out / "manifest.json", merge_manifest(out / "manifest.json", reports, run))
    for r in reports:
        for var, v in r["variants"].items():
            c = v["convention"]
            print(f"{r['split']:>5}/{var}: {v['videos_kept']:>6} videos  {v['title_pairs']:>7} title pairs  "
                  f"labels from {v['label_sources']}  convention={c['chosen']} (marker agreement {c['agreement']})")
    return 0


def merge_manifest(path: Path, reports: list[dict], run: dict) -> dict:
    """Fold this run's split reports into an existing manifest (replaced per split/variant), so
    earlier runs' entries survive; checksums are recomputed for every file still on disk."""
    old = json.loads(path.read_text()) if path.exists() else {}
    splits = {s["split"]: s for s in old.get("splits", [])}
    for r in reports:
        if r["split"] in splits:
            splits[r["split"]]["n_raw"] = r["n_raw"]
            splits[r["split"]]["variants"].update(r["variants"])
        else:
            splits[r["split"]] = r
    order = {"train": 0, "val": 1, "test": 2}
    merged = sorted(splits.values(), key=lambda s: (order.get(s["split"], 9), s["split"]))
    files = {v["file"]: sha1_file(v["file"]) for s in merged for v in s["variants"].values() if Path(v["file"]).exists()}
    return {**run, "runs": old.get("runs", []) + [run], "splits": merged, "sha1": files}


def eda(cfg) -> int:
    """Statistics + the train-split values the baselines use (fixed-window N, min segment length)."""
    from lecture_navigator.data.eda import run_eda

    out = Path(cfg["paths"]["eda"]).parent
    res = run_eda(cfg["paths"]["processed"], out, tuple(cfg["eda"]["splits"]), make_plots=cfg["eda"]["plots"])
    print((out / "ytseg_eda.md").read_text())
    if res.get("plots"):
        print("plots:", *res["plots"], sep="\n  ")
    return 0


# ============================================================================================
# MIT OCW evaluation set
# ============================================================================================
def eval_set(cfg) -> int:
    """Runs ``eval_set.steps`` in order (the judgment calls -- lectures, queries -- stay human)."""
    from lecture_navigator.data import eval_set as es
    from lecture_navigator.evaluation.agreement import fmt_time

    e, p = cfg["eval_set"], cfg["paths"]
    root, all_path = Path(p["eval_dir"]), Path(p["queries_all"])
    transcripts = lambda: es.load_transcripts(p["transcripts"]) if Path(p["transcripts"]).exists() else {}  # noqa: E731

    def queries() -> list[dict]:
        if not all_path.exists():
            raise SystemExit(f"{all_path} not found; run the import-queries step first")
        return read_jsonl(all_path)

    for step in e["steps"]:
        if step == "init":
            root.mkdir(parents=True, exist_ok=True)
            man = Path(p["lectures"])
            if man.exists() and not e["force"]:
                print(f"{man} exists (set eval_set.force: true to overwrite)")
            else:
                example = {k: f"<{v}>" for k, v in es.LECTURE_FIELDS.items()} | {"speaker_accent": "unknown"}
                header = "# One entry per lecture. Field meanings:\n" + "".join(f"#   {k}: {v}\n" for k, v in es.LECTURE_FIELDS.items())
                man.write_text(header + yaml.safe_dump({"lectures": [example]}, sort_keys=False))
                print("wrote", man)
            if not Path(p["query_sheet"]).exists() or e["force"]:
                write_csv(p["query_sheet"], [], ["query_id", "lecture_id", "query", "answer_start", "answer_end", "query_type", "author", "notes"])
                print("wrote", p["query_sheet"], "(times as m:ss or h:mm:ss; query_type = lexical|paraphrase|conceptual)")
        elif step == "check-licenses":
            rows, ok = es.check_licenses(es.load_manifest(p["lectures"]))
            w = max((len(r["lecture_id"]) for r in rows), default=10)
            for r in rows:
                print(f"{r['status']}  {r['lecture_id']:<{w}}  {r['license'] or '-':<18} {r['issues']}")
            write_csv(root / "license_audit.csv", rows)
            print("ALL PASS" if ok else "FAILURES PRESENT", "->", root / "license_audit.csv")
            if not ok:
                return 1
        elif step == "import-queries":
            print(f"{len(es.import_queries_csv(p['query_sheet'], all_path))} queries -> {all_path}")
        elif step == "validate":
            lecs = es.load_manifest(p["lectures"]) if Path(p["lectures"]).exists() else None
            errors, warnings, stats = es.validate_queries(queries(), transcripts(), lecs)
            print(*(f"ERROR   {x}" for x in errors), *(f"warning {x}" for x in warnings), sep="\n")
            write_csv(root / "query_stats.csv", stats)
            ov = [s["lexical_overlap"] for s in stats if "lexical_overlap" in s]
            types = Counter(s["query_type"] or "(blank)" for s in stats)
            print("query types:", ", ".join(f"{k} {v}" for k, v in sorted(types.items())))
            if ov:
                print(f"lexical overlap with answer span: mean {sum(ov) / len(ov):.2f}; >=0.8 for {sum(o >= 0.8 for o in ov)}/{len(ov)} queries")
            print(f"{len(errors)} errors, {len(warnings)} warnings -> {root / 'query_stats.csv'}")
            if errors:
                return 1
        elif step == "split":
            if es.validate_queries(queries())[0]:
                raise SystemExit("fix validation errors before splitting")
            dev, test = es.write_split(all_path, root, e["n_dev"], e["split_seed"], e["force"])
            print(f"dev  -> {dev} ({len(read_jsonl(dev))})\ntest -> {test} ({len(read_jsonl(test))})")
        elif step == "peer-sheet":
            sheet = es.make_peer_sheet(queries(), es.load_manifest(p["lectures"]), p["peer_sheet"], n=e["peer_n"], seed=e["peer_seed"])
            print(f"{len(sheet)} queries -> {p['peer_sheet']} (answers hidden; times as m:ss)")
        elif step == "agreement":
            rep = es.peer_agreement(queries(), p["peer_answers"], transcripts(), bin_sec=e["kappa_bin_sec"])
            write_json(_out(cfg) / "query_agreement.json", rep)
            m, r = rep["mean_iou"], rep["rule_agreement"]
            print(f"queries: {rep['queries']}\nCohen's kappa ({rep['bin_sec']:.0f}s bins): {rep['cohens_kappa_binned']:.3f} ({rep['kappa_band']})")
            print(f"mean IoU: {m['estimate']:.3f} [{m['low']:.3f}, {m['high']:.3f}]   rule agreement: {r['estimate']:.2f} [{r['low']:.2f}, {r['high']:.2f}]")
            for q in rep["per_query"]:
                if not q["rule_agree"]:
                    print(f"  disagreement {q['query_id']}: IoU {q['iou']}, start diff {q['start_diff_s']:+.0f}s -> discuss and adjudicate")
        elif step == "context":
            q = {r["query_id"]: r for r in queries()}.get(e["context_query"]) or sys.exit(f"unknown query {e['context_query']}")
            print(f"{q['query_id']} [{q['lecture_id']}] {q['query']!r}  answer {fmt_time(q['answer_start'])}–{fmt_time(q['answer_end'])}\n")
            margin = e["context_margin_sec"]
            for s in transcripts()[q["lecture_id"]].sentences:
                if q["answer_start"] - margin <= s.start <= q["answer_end"] + margin:
                    print(f"{'>>' if q['answer_start'] <= s.start <= q['answer_end'] else '  '} {fmt_time(s.start):>8}  {s.text}")
        else:
            raise SystemExit(f"unknown eval_set step {step!r}")
    return 0


def transcribe(cfg) -> int:
    """Whisper (word timestamps, cached) for every licence-PASS lecture in the manifest, or for
    the single file in ``transcribe.audio`` (no manifest entry or licence check needed)."""
    from lecture_navigator.asr.whisper import WhisperConfig, WhisperTranscriber
    from lecture_navigator.data.eval_set import check_licenses, load_manifest

    t, p = cfg["transcribe"], cfg["paths"]
    tr = WhisperTranscriber(WhisperConfig(**t["whisper"]), cache_dir=p["asr_cache"])
    out = Path(p["transcripts"])
    if a := t.get("audio"):
        tx, meta = tr.transcribe(a["path"], a["lecture_id"], a.get("video_url"))
        write_json(out / f"{tx.lecture_id}.json", tx.model_dump())
        print(f"{tx.lecture_id}: {len(tx.sentences)} sentences, {meta['duration'] / 60:.1f} min")
        return 0
    lectures = load_manifest(p["lectures"])
    audit = {r["lecture_id"]: r for r in check_licenses(lectures)[0]}
    rows = []
    for lec in lectures:
        if t["only"] and lec.lecture_id not in t["only"]:
            continue
        if audit[lec.lecture_id]["status"] != "PASS" and not t["skip_license_check"]:
            log.error("%s: licence check FAILED (%s) -- not transcribing", lec.lecture_id, audit[lec.lecture_id]["issues"])
            continue
        if lec.audio_path:
            media = Path(lec.audio_path)
        elif lec.download_url:
            media = Path(p["media"]) / f"{lec.lecture_id}{Path(lec.download_url.split('?')[0]).suffix or '.mp4'}"
            if not (media.exists() and media.stat().st_size > 0):
                media.parent.mkdir(parents=True, exist_ok=True)
                part = media.with_suffix(media.suffix + ".part")
                log.info("downloading %s", lec.download_url)
                req = urllib.request.Request(lec.download_url, headers={"User-Agent": t["user_agent"]})
                with urllib.request.urlopen(req, timeout=t["download_timeout_sec"]) as r, open(part, "wb") as f:
                    shutil.copyfileobj(r, f, length=1 << 20)
                part.rename(media)
        else:
            log.error("%s: no audio_path or download_url", lec.lecture_id)
            continue
        tx, meta = tr.transcribe(media, lec.lecture_id, lec.video_url or None)
        write_json(out / f"{lec.lecture_id}.json", tx.model_dump())
        rows.append({"lecture_id": lec.lecture_id, "sentences": len(tx.sentences), **{k: meta[k] for k in ("model", "duration", "seconds")}})
        print(f"{lec.lecture_id}: {len(tx.sentences)} sentences, {meta['duration'] / 60:.1f} min audio, {meta['seconds']:.0f}s")
    write_json(out / "_transcription_log.json", rows)
    return 0


# ============================================================================================
# segmentation
# ============================================================================================
def segmentation(cfg) -> int:
    """Tune each method's grid on ``tune_split``, then score every split in ``splits`` (F1 / Pk /
    WindowDiff with bootstrap CIs, paired WindowDiff vs the fixed-window baseline)."""
    from lecture_navigator.evaluation.segmentation import evaluate_segmenter

    s, seed, out = cfg["segmentation"], cfg["seed"], _out(cfg)
    if s["tune_split"] == "test":
        raise SystemExit("refusing to tune on the test split")
    methods = [m for m in s["methods"] if _usable(m, cfg)]
    for split, max_videos in s["splits"].items():
        vids = _sample(load_videos(Path(cfg["paths"]["processed"]) / f"ytseg_{split}.jsonl"), max_videos, seed)
        docs = [(v.video_id, v.sentences, v.labels) for v in vids]
        log.info("%d %s documents, methods=%s", len(docs), split, methods)
        if split == s["tune_split"]:
            best = {}
            for name in methods:
                grid = s["grid"].get(name)
                if not grid:
                    continue
                trials = []
                for values in itertools.product(*grid.values()):
                    params = dict(zip(grid, values))
                    agg, _ = evaluate_segmenter(make_segmenter(name, cfg, use_tuned=False, **params), docs, n_boot=s["tune_n_boot"], seed=seed)
                    trials.append((agg[s["tune_metric"]].estimate, params, agg["f1"].estimate))
                    log.info("tune %-10s %s -> %s=%.4f f1=%.4f", name, params, s["tune_metric"], trials[-1][0], trials[-1][2])
                lower = s["tune_metric"] in ("windowdiff", "pk")
                score, params, f1 = sorted(trials, key=lambda t: t[0] if lower else -t[0])[0]
                best[name] = {"params": params, s["tune_metric"]: score, "f1": f1, "trials": len(trials)}
            write_json(cfg["paths"]["tuned"], best)
            print("tuned ->", cfg["paths"]["tuned"], *(f"\n  {k:<10} {v['params']}" for k, v in best.items()))

        tol, n_boot = s["tolerance_sentences"], cfg["n_boot"]
        rows, per_doc, results, wd = [], [], {}, {}
        for name in methods:
            t0 = time.time()
            agg, scores = evaluate_segmenter(make_segmenter(name, cfg), docs, tolerance=tol, n_boot=n_boot, seed=seed, progress=True)
            agg["seconds"] = round(time.time() - t0, 1)
            results[name] = {"metrics": agg, "params": {k: v for k, v in resolve_segmenter_params(name, cfg).items() if k != "encoder"}}
            rows.append({"system": name, "f1": agg["f1"], f"f1_tol{tol}": agg[f"f1_tol{tol}"], "pk": agg["pk"],
                         "windowdiff": agg["windowdiff"], "segs/doc": f"{agg['hyp_segments_per_doc']:.1f}"})
            per_doc += [{"system": name, **d.__dict__} for d in scores]
            wd[name] = [d.windowdiff for d in scores]
        for name in wd.keys() - {"fixed"} if "fixed" in wd else ():
            results[name]["vs_fixed_windowdiff"] = paired_bootstrap(wd[name], wd["fixed"], n_boot=n_boot, seed=seed).to_dict()
        rows.append({"system": "(reference)", "segs/doc": f"{sum(sum(lbl) for *_, lbl in docs) / max(1, len(docs)):.1f}"})
        stem = out / f"segmentation_{split}"
        md = write_table(stem, rows, ["f1", f"f1_tol{tol}", "pk", "windowdiff", "segs/doc"],
                         caption=f"Topic segmentation on YTSeg {split} ({len(docs)} videos; 95% bootstrap CIs)")
        write_json(stem.with_suffix(".json"), {"split": split, "documents": len(docs), "results": results})
        write_csv(out / f"segmentation_{split}_per_doc.csv", per_doc)
        if split == "test":  # logged once results exist, so a crashed run is not counted as a test use
            record_test_run(out, "segmentation", cfg)
        print(md)
    return 0


# ============================================================================================
# titles
# ============================================================================================
def titles(cfg) -> int:
    """TF-IDF keywords vs fine-tuned T5 on YTSeg[Titles]: ROUGE-L (+ BERTScore), or the blinded
    manual-rating sheet, and scoring of filled-in rater sheets."""
    from lecture_navigator.evaluation.titles import RATING_GUIDE, evaluate_titles, make_rating_sheet, score_rating_sheets

    t, out, seed, n_boot = cfg["titles"], _out(cfg), cfg["seed"], cfg["n_boot"]
    if t["rating_files"]:
        res = score_rating_sheets([read_csv(f) for f in t["rating_files"]], read_csv(out / "titles_rating_key.csv"))
        write_json(out / "titles_manual_ratings.json", res)
        print(*(f"{k} {v}" for k, v in res.items()), sep="\n")
        return 0  # scoring ratings never re-evaluates titles or touches the test ledger
    if t["bertscore"] and not t["rating_sheet"] and importlib.util.find_spec("bert_score") is None:
        log.error("titles.bertscore is true but bert-score is not installed: pip install -e '.[eval]' (or set bertscore: false)")
        return 1
    tfidf = tfidf_titler(cfg)
    for split in t["splits"]:
        rows = _sample(read_jsonl(Path(cfg["paths"]["processed"]) / f"ytseg_titles_{split}.jsonl"), t["max_examples"], seed)
        if not rows:
            log.warning("no title pairs in the %s split; skipping it", split)
            continue
        texts, refs = [r["text"] for r in rows], [r["title"] for r in rows]
        preds = {"tfidf": tfidf.generate(texts)}
        if checkpoint_exists(t["t5_model_dir"]):
            from lecture_navigator.titling.generate import TitleGenerator

            preds["t5"] = TitleGenerator(str(t["t5_model_dir"])).generate(texts)
        else:
            log.warning("T5 checkpoint not found at %s: evaluating the TF-IDF baseline only", t["t5_model_dir"])

        if t["rating_sheet"]:
            items = [{"id": f"t{i}", "text": x, "reference": r, **{s: p[i] for s, p in preds.items()}} for i, (x, r) in enumerate(zip(texts, refs))]
            sheet, key = make_rating_sheet(items, list(preds), n=t["manual_sample"], seed=seed)
            write_csv(out / "titles_rating_sheet.csv", sheet)
            write_csv(out / "titles_rating_key.csv", key)
            (out / "titles_rating_GUIDE.txt").write_text(RATING_GUIDE + "\n")
            if split == "test":
                record_test_run(out, "titles_rating_sheet", cfg)
            print(f"rating sheet -> {out / 'titles_rating_sheet.csv'} (give raters this + the GUIDE, keep the key private)")
            continue

        table, results, per = [], {}, {}
        for system, p in preds.items():
            agg, per[system] = evaluate_titles(p, refs, use_bertscore=t["bertscore"], n_boot=n_boot, seed=seed,
                                               **({"model_type": t["bertscore_model"]} if t["bertscore"] else {}))
            results[system] = {k: v.to_dict() for k, v in agg.items()}
            table.append({"system": system, "rougeL": agg["rougeL"], "bertscore_f1": agg.get("bertscore_f1"), "words": agg["pred_len_words"]})
        if {"t5", "tfidf"} <= set(per):
            results["t5_vs_tfidf_rougeL"] = paired_bootstrap(per["t5"]["rougeL"], per["tfidf"]["rougeL"], n_boot=n_boot, seed=seed).to_dict()
        table.append({"system": "(creator titles)", "words": sum(len(r.split()) for r in refs) / len(refs)})
        stem = out / f"titles_{split}"
        md = write_table(stem, table, ["rougeL", "bertscore_f1", "words"], caption=f"Title generation on YTSeg[Titles] {split} (n={len(refs)}; BERTScore F1 is baseline-rescaled, so 0 ≈ unrelated text)")
        write_json(stem.with_suffix(".json"), {"n": len(refs), "results": results})
        write_csv(out / f"titles_{split}_examples.csv", [{"reference": r, **{s: p[i] for s, p in preds.items()}} for i, r in enumerate(refs[: t["example_rows"]])])
        if split == "test":
            record_test_run(out, "titles", cfg)
        print(md)
    return 0


# ============================================================================================
# retrieval
# ============================================================================================
def _segmentations(cfg, transcripts) -> dict[str, dict]:
    from lecture_navigator.segmentation.baselines import FixedWindowSegmenter

    r, segs = cfg["retrieval"], {}
    for name in r["segmenters"]:
        if name != "fixed_time" and _usable(name, cfg):
            # retrieval may use its own operating point, tuned on the dev queries (segmenter_params)
            seg = make_segmenter(name, cfg, **(r.get("segmenter_params") or {}).get(name, {}))
            segs[name] = {lid: segment_transcript(seg, t) for lid, t in transcripts.items()}
    if "fixed_time" in r["segmenters"]:
        sec = r["fixed_time_seconds"]
        if sec == "auto":  # median YTSeg *train* chapter duration: independent of every compared system
            sec = eda_recommendations(cfg).get("fixed_window_seconds") or r["fixed_time_fallback_seconds"]
            log.info("fixed_time window = %ss", sec)
        seg = FixedWindowSegmenter(seconds=float(sec))
        segs[f"fixed_{int(sec)}s"] = {lid: segment_transcript(seg, t) for lid, t in transcripts.items()}
    return segs


def retrieval(cfg) -> int:
    """Segmentation x retriever ablation on the OCW queries (+/- tolerance rule), every system
    compared with the baseline by a paired bootstrap on reciprocal rank (Holm-corrected)."""
    from lecture_navigator.data.eval_set import load_queries, load_transcripts
    from lecture_navigator.evaluation.retrieval import compare_to_baseline, evaluate_retrieval, oracle_segment_ceiling, summarize

    r, out, split = cfg["retrieval"], _out(cfg), cfg["retrieval"]["split"]
    n_boot, seed, tol, top_k, ks = cfg["n_boot"], cfg["seed"], r["tolerance_sec"], r["top_k"], r["hit_ks"]
    transcripts = load_transcripts(cfg["paths"]["transcripts"])
    queries = load_queries(cfg["paths"][f"queries_{split}"])
    missing = {q.lecture_id for q in queries} - set(transcripts)
    if missing:
        raise SystemExit(f"queries reference lectures without transcripts: {sorted(missing)}")
    log.info("%d %s queries over %d lectures", len(queries), split, len(transcripts))

    segmentations = _segmentations(cfg, transcripts)
    for name, by_lec in segmentations.items():
        add_titles(by_lec, r["titles"], cfg)
        write_json(out / f"segments_{split}" / f"{name}.json", {lid: [s.model_dump() for s in ss] for lid, ss in by_lec.items()})

    bank = RetrieverBank(r)
    factory = lambda m, tag="", by_lec=None: lambda lid: bank.get(m, lid, (by_lec or {}).get(lid), transcripts[lid], tag=tag)  # noqa: E731
    per_system, meta = {}, {}
    if "keyword" in r["retrievers"]:
        per_system["keyword (raw transcript)"] = evaluate_retrieval("keyword (raw transcript)", factory("keyword"), queries, tol, top_k, ks)
    for seg_name, by_lec in segmentations.items():
        ceiling = oracle_segment_ceiling(by_lec, queries, tol)
        n_segs = statistics.mean(len(v) for v in by_lec.values())
        for m in r["retrievers"]:
            if m != "keyword":
                name = f"{seg_name} + {m}"
                per_system[name] = evaluate_retrieval(name, factory(m, seg_name, by_lec), queries, tol, top_k, ks)
                meta[name] = {"segmenter": seg_name, "retriever": m, "ceiling": ceiling, "segments_per_lecture": n_segs}

    baseline = next((k for k in per_system if k.startswith(r["baseline"])), None)
    if baseline is None:
        baseline = next(iter(per_system))
        log.warning("configured baseline %r was not run; comparing every system against %r instead", r["baseline"], baseline)
    cmp = compare_to_baseline(per_system, baseline, metric="rr", n_boot=n_boot, seed=seed)
    rows = []
    for name, res in per_system.items():
        s, c = summarize(res, n_boot=n_boot, seed=seed, ks=ks), cmp.get(name, {})
        m = meta.setdefault(name, {"segmenter": "–", "retriever": "keyword", "ceiling": None, "segments_per_lecture": None})
        rows.append({"system": name, **{f"hit@{k}": s[f"hit@{k}"] for k in ks}, "mrr": s["mrr"],
                     "Δmrr vs base": f"{c['mean_diff']:+.3f}{'*' if c.get('significant') else ''}" if c else "–",
                     "ceiling": m["ceiling"], "latency_p50_ms": s["latency_ms_p50"]})
        m.update({"metrics": {k: (v.to_dict() if hasattr(v, "to_dict") else v) for k, v in s.items()}, "vs_baseline": c})
    stem = out / f"retrieval_{split}"
    md = write_table(stem, rows, [*(f"hit@{k}" for k in ks), "mrr", "Δmrr vs base", "ceiling", "latency_p50_ms"],
                     caption=f"Retrieval on MIT OCW {split} queries (n={len(queries)}, ±{tol}s rule, titles={r['titles']}). "
                             f"* = paired bootstrap vs '{baseline}' significant after Holm correction. 'ceiling' = share of queries any segment can hit.")
    write_json(stem.with_suffix(".json"), {"split": split, "queries": len(queries), "baseline": baseline, "titles": r["titles"], "systems": meta})
    write_csv(out / f"retrieval_{split}_per_query.csv", [q.flat() for rs in per_system.values() for q in rs])
    if split == "test":
        record_test_run(out, "retrieval", cfg)
    print(md)
    return 0


# ============================================================================================
# ASR noise
# ============================================================================================
def asr_noise(cfg) -> int:
    """``ytseg``: reference captions vs Whisper transcripts on the same videos -> WER and
    segmentation / retrieval deltas. ``retranscribe``: add a w<model> variant from YTSeg audio
    (GPU). ``ocw``: Whisper WER per OCW lecture vs OCW's own transcripts."""
    from lecture_navigator.asr.noise import match_videos, ocw_wer, retranscribe_ytseg, run_degradation

    n, processed, out, seed = cfg["asr_noise"], Path(cfg["paths"]["processed"]), _out(cfg), cfg["seed"]
    for task in n["tasks"]:
        if task == "retranscribe":
            rt = n["retranscribe"]
            dest = processed / f"ytseg_test_w{rt['model']}.jsonl"
            k = retranscribe_ytseg(load_videos(processed / "ytseg_test.jsonl"), dest, whisper_model=rt["model"], n=rt["n"],
                                   seed=seed, work_dir=rt["work_dir"], cache_dir=cfg["paths"]["asr_cache"])
            print(f"wrote {k} videos -> {dest}  (add w{rt['model']} to asr_noise.variants)")
        elif task == "ocw":
            from lecture_navigator.data.eval_set import load_manifest, load_transcripts

            res = ocw_wer(load_manifest(cfg["paths"]["lectures"]), load_transcripts(cfg["paths"]["transcripts"]))
            write_json(out / "asr_ocw_wer.json", res)
            if res["lectures"]:
                write_table(out / "asr_ocw_wer", [{"system": x["lecture_id"], "accent": x["speaker_accent"], "WER": x["wer"], "ref words": x["ref_words"]}
                                                  for x in res["lectures"]], ["accent", "WER", "ref words"],
                            caption="Whisper WER per OCW lecture vs OCW transcripts (descriptive)", bold_best=False)
            print(res["by_accent"] or "no lectures with reference_transcript in the manifest")
        elif task == "ytseg":
            if (rc := _asr_ytseg(cfg, n, processed, out, seed, match_videos, run_degradation)) != 0:
                return rc
        else:
            raise SystemExit(f"unknown asr_noise task {task!r}")
    return 0


def _asr_ytseg(cfg, n, processed, out, seed, match_videos, run_degradation) -> int:
    ref_all = load_videos(processed / "ytseg_test.jsonl")
    segmenters = {s: make_segmenter(s, cfg) for s in n["segmenters"] if _usable(s, cfg)}
    if n["retriever"] == "bm25":
        from lecture_navigator.retrieval.bm25 import BM25Retriever as retriever_factory
    else:
        bank = RetrieverBank(cfg["retrieval"])
        retriever_factory = lambda: bank.build(n["retriever"])  # noqa: E731
    loaded = {}
    for variant in n["variants"]:
        path = processed / f"ytseg_test_{variant}.jsonl"
        if not path.exists():
            log.error("missing %s (add %s to data.splits.test, or run the retranscribe task)", path, variant)
            continue
        loaded[variant] = match_videos(ref_all, load_videos(path))
    # every variant is evaluated on the SAME videos (those present in all variants), so the rows
    # of one table are comparable -- e.g. a 100-video Whisper-base file restricts wt/wl to those 100
    common = set.intersection(*({r.video_id for r, _ in p} for p in loaded.values())) if loaded else set()
    if not common:
        log.error("no video is present in every variant %s; nothing to compare", sorted(loaded) or "(none loaded)")
        return 1
    chosen = set(_sample(sorted(common), n["max_videos"], seed))
    ci = lambda d: f"{d['mean_diff']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]"  # noqa: E731
    table, results = [], {}
    for variant, all_pairs in loaded.items():
        pairs = [p for p in all_pairs if p[0].video_id in chosen]
        log.info("variant %s: %d paired videos (shared subset)", variant, len(pairs))
        res = run_degradation(pairs, segmenters, retriever_factory, n_boot=n["n_boot"], seed=seed)
        write_csv(out / f"asr_noise_{variant}_per_video.csv", res.pop("per_video"))
        results[variant] = res
        for s, r in res["segmentation"].items():
            rr = res["retrieval"].get(s, {})
            table.append({"system": f"{variant} / {s}", "WER": res["corpus_wer"], "WD ref": r["windowdiff"]["ref"], "WD asr": r["windowdiff"]["asr"],
                          "ΔWD": ci(r["windowdiff"]["delta_asr_minus_ref"]),
                          "ΔMRR (title→seg)": ci(rr["rr"]["delta_asr_minus_ref"]) if rr else "–",
                          "ρ(WER, ΔWD)": r["spearman_wer_vs_delta_wd"]["rho"]})
        if "gold" in res["retrieval"]:
            table.append({"system": f"{variant} / gold segments", "WER": res["corpus_wer"],
                          "ΔMRR (title→seg)": ci(res["retrieval"]["gold"]["rr"]["delta_asr_minus_ref"])})
    write_json(out / "asr_noise.json", results)
    print(write_table(out / "asr_noise", table, ["WER", "WD ref", "WD asr", "ΔWD", "ΔMRR (title→seg)", "ρ(WER, ΔWD)"],
                      caption="ASR noise on YTSeg test: reference captions vs Whisper transcripts (Δ = ASR − ref, paired bootstrap 95% CI)", bold_best=False))
    print("WER by speaker_category:", {v: r["by_speaker_category"] for v, r in results.items()})
    return 0


# ============================================================================================
# error analysis
# ============================================================================================
def error_analysis(cfg) -> int:
    """Every top-1 retrieval miss with a first-pass category (``manual_category`` is filled in by
    hand and kept on rerun while the query's top-1 is unchanged), plus the near-miss share of missed segmentation boundaries on YTSeg.

      no_segment_can_hit  no segment start falls in the tolerance window -> segmentation's fault
      near_miss           top-1 within ``near_miss_sec`` of the answer but outside the tolerance
      asr_suspect         a query word is absent from the answer but a close spelling is present
      lexical_gap         query shares < ``lexical_gap_below`` of its content words with the answer
      ranking             a hit was available but ranked lower
    """
    from lecture_navigator.data.eval_set import lexical_overlap, load_queries, load_transcripts, text_in_range
    from lecture_navigator.evaluation.agreement import fmt_time
    from lecture_navigator.evaluation.retrieval import is_hit
    from lecture_navigator.utils.text import content_words

    e, out, tol = cfg["error_analysis"], _out(cfg), cfg["retrieval"]["tolerance_sec"]
    split = e["split"]

    def asr_suspect(query: str, answer: str) -> list[str]:
        ans = set(content_words(answer))
        return [f"{w}→{c[0]}" for w in content_words(query) if len(w) >= e["asr_suspect"]["min_len"] and w not in ans
                and (c := difflib.get_close_matches(w, ans, n=1, cutoff=e["asr_suspect"]["cutoff"]))]

    systems = read_json(out / f"retrieval_{split}.json")["systems"]
    system = e["system"] or max(systems, key=lambda s: systems[s]["metrics"]["mrr"]["estimate"])
    seg_file = out / f"segments_{split}" / f"{systems[system].get('segmenter')}.json"
    segs = read_json(seg_file) if seg_file.exists() else {}
    rows = [r for r in read_csv(out / f"retrieval_{split}_per_query.csv") if r["system"] == system]
    queries = {q.query_id: q for q in load_queries(cfg["paths"][f"queries_{split}"])}
    transcripts = load_transcripts(cfg["paths"]["transcripts"])
    csv_path = out / f"error_analysis_{split}.csv"
    previous = {x["query_id"]: x for x in read_csv(csv_path)} if csv_path.exists() else {}
    errors, dropped = [], []
    for r in rows:
        if float(r["hit@1"]) == 1.0:
            continue
        q = queries[r["query_id"]]
        t = transcripts[q.lecture_id]
        answer = text_in_range(t, q.answer_start, q.answer_end)
        top1 = float(r["top1_start"]) if r["top1_start"] not in ("", "None") else None
        lex, sus = lexical_overlap(q.query, answer), asr_suspect(q.query, answer)
        can_hit = any(is_hit(s["start"], q.answer_start, q.answer_end, tol) for s in segs.get(q.lecture_id, [])) if segs else True
        if not can_hit:
            cat = "no_segment_can_hit"
        elif top1 is not None and min(abs(top1 - q.answer_start), abs(top1 - q.answer_end)) <= e["near_miss_sec"]:
            cat = "near_miss"
        elif sus:
            cat = "asr_suspect"
        elif lex < e["lexical_gap_below"]:
            cat = "lexical_gap"
        else:
            cat = "ranking"
        top1_str = fmt_time(top1) if top1 is not None else "none"
        prev = previous.get(q.query_id, {})
        manual = prev.get("manual_category", "") if prev.get("top1") == top1_str else ""
        if prev.get("manual_category") and not manual:
            dropped.append(q.query_id)
        errors.append({
            "query_id": q.query_id, "lecture_id": q.lecture_id, "query": q.query,
            "answer": f"{fmt_time(q.answer_start)}–{fmt_time(q.answer_end)}",
            "top1": top1_str, "first_hit_rank": r["first_hit_rank"] or "none",
            "auto_category": cat, "manual_category": manual, "lexical_overlap": round(lex, 2), "asr_suspects": "; ".join(sus),
            "answer_excerpt": answer[:e["excerpt_chars"]],
            "top1_excerpt": text_in_range(t, top1, top1 + e["top1_excerpt_sec"])[:e["excerpt_chars"]] if top1 is not None else "",
        })
    gone = [k for k, x in previous.items() if x.get("manual_category") and k not in {r["query_id"] for r in errors}]
    if dropped or gone:
        log.warning("manual_category not carried over (top-1 changed or no longer a miss): %s", ", ".join(dropped + gone))
    write_csv(csv_path, errors)
    counts = Counter(x["auto_category"] for x in errors)
    manual = Counter(x["manual_category"] for x in errors if x["manual_category"])
    lines = [f"# Error analysis — {system} ({split})", "", f"{len(errors)} top-1 misses out of {len(rows)} queries"
             + (f"; {sum(manual.values())} labelled by hand." if manual else "."), "",
             "| category | auto | manual |" if manual else "| category | count |", "|---|---|---|" if manual else "|---|---|",
             *(f"| {k} | {counts.get(k, 0)} | {manual.get(k, 0)} |" if manual else f"| {k} | {counts[k]} |"
               for k in sorted(set(counts) | set(manual), key=lambda k: (-counts.get(k, 0), k))), "", "## Examples", ""]
    if manual:
        agree = sum(x["manual_category"] == x["auto_category"] for x in errors if x["manual_category"])
        lines[4:4] = [f"Auto category agrees with the manual label on {agree}/{sum(manual.values())}.", ""]
    for category in counts:
        for ex in [x for x in errors if x["auto_category"] == category][: e["examples_per_category"]]:
            lines += [f"**{category}** — `{ex['query_id']}` “{ex['query']}” (answer {ex['answer']}, top-1 {ex['top1']})", "",
                      f"> answer: {str(ex['answer_excerpt'])[:200]}…", ">", f"> top-1: {str(ex['top1_excerpt'])[:200]}…", ""]
    seg_csv = next((p for p in (out / "segmentation_test_per_doc.csv", out / "segmentation_val_per_doc.csv") if p.exists()), None)
    if seg_csv:
        agg: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
        for d in read_csv(seg_csv):
            agg[d["system"]][0] += int(d["fn"])
            agg[d["system"]][1] += int(d["tp_tol"]) - int(d["tp"])
        k = cfg["segmentation"]["tolerance_sentences"]
        lines += [f"## Segmentation: missed boundaries that were near misses (±{k} sentences)", "", "| method | missed | near misses | share |", "|---|---|---|---|"]
        lines += [f"| {m} | {fn} | {near} | {near / fn:.0%} |" if fn else f"| {m} | 0 | 0 | – |" for m, (fn, near) in agg.items()]
    (out / f"error_analysis_{split}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]), f"\n-> {out / f'error_analysis_{split}.md'} and .csv (fill in manual_category)")
    return 0


# ============================================================================================
# demo index, user test, report tables
# ============================================================================================
def baseline_index(cfg) -> int:
    """API segment index from BASELINE components (same format as Bijay's build_index.py), so the
    API + plugin can be demoed and user-tested without trained models."""
    from lecture_navigator.data.eval_set import load_transcripts
    from lecture_navigator.segmentation.baselines import FixedWindowSegmenter

    b = cfg["baseline_index"]
    seg_params = (cfg["retrieval"].get("segmenter_params") or {}).get(b["segmenter"], {})  # the demo is a search UI
    seg = FixedWindowSegmenter(seconds=b["fixed_seconds"]) if b["segmenter"] == "fixed" else make_segmenter(b["segmenter"], cfg, **seg_params)
    segs = {lid: segment_transcript(seg, t) for lid, t in load_transcripts(cfg["paths"]["transcripts"]).items()}
    add_titles(segs, b["titles"], cfg)
    for lid, ss in segs.items():
        print(f"{lid}: {len(ss)} segments ({b['segmenter']})")
    write_json(cfg["paths"]["index"], {lid: [s.model_dump() for s in ss] for lid, ss in segs.items()})
    print("index ->", cfg["paths"]["index"])
    if seg_params and cfg["paths"].get("chapters_index"):  # search units differ from chapters: also write
        chap_seg = make_segmenter(b["segmenter"], cfg)     # display chapters at the val-tuned operating point
        chaps = {lid: segment_transcript(chap_seg, t) for lid, t in load_transcripts(cfg["paths"]["transcripts"]).items()}
        add_titles(chaps, b["titles"], cfg)
        write_json(cfg["paths"]["chapters_index"], {lid: [s.model_dump() for s in ss] for lid, ss in chaps.items()})
        print("chapters ->", cfg["paths"]["chapters_index"], {lid: len(ss) for lid, ss in chaps.items()})
    return 0


def user_test(cfg) -> int:
    """Plugin user-test logs (+ optional SUS CSV) -> success, time-on-task, queries/task, SUS per
    condition, and within-participant Wilcoxon tests. Failed / abandoned tasks count as the time
    cap; CIs are bootstrapped over participants (tasks are nested in participants)."""
    u, out = cfg["user_test"], _out(cfg) / "user_test"
    cap = float(u["time_cap_sec"])
    tasks = []
    for p in sorted(glob.glob(cfg["paths"]["user_logs"])):
        d = json.loads(Path(p).read_text())
        tasks += [{**r, "participant": d["participant"], "condition": d["condition"]} for r in d["results"]]
    if not tasks:
        raise SystemExit(f"no task results in {cfg['paths']['user_logs']}")
    sus = defaultdict(list)
    if Path(cfg["paths"]["sus"]).exists():
        for row in read_csv(cfg["paths"]["sus"]):
            sus[row["condition"]].append(sus_score(row))
    capped = lambda t: min(float(t["seconds"]), cap) if t["success"] else cap  # noqa: E731
    per: defaultdict[tuple, dict] = defaultdict(lambda: {"ok": [], "time": []})
    for t in tasks:
        per[(t["participant"], t["condition"])]["ok"].append(float(t["success"]))
        per[(t["participant"], t["condition"])]["time"].append(capped(t))
    pp = {k: {"success": statistics.mean(v["ok"]), "time": statistics.median(v["time"])} for k, v in per.items()}
    conds = sorted({t["condition"] for t in tasks})
    rows, summary = [], {}
    for cond in conds:
        ts = [t for t in tasks if t["condition"] == cond]
        parts = sorted({t["participant"] for t in ts})
        ok_times = [t["seconds"] for t in ts if t["success"]]
        s = {"participants": len(parts), "tasks": len(ts),
             "success": bootstrap_ci([pp[(p, cond)]["success"] for p in parts], n_boot=u["n_boot"], seed=cfg["seed"]),
             "median_time_s": statistics.median(capped(t) for t in ts),
             "median_time_successful_s": statistics.median(ok_times) if ok_times else float("nan"),
             "queries_per_task": statistics.mean(t["queries"] for t in ts),
             "sus": bootstrap_ci(sus[cond], n_boot=u["n_boot"], seed=cfg["seed"]) if sus.get(cond) else None}
        summary[cond] = {k: (v.to_dict() if hasattr(v, "to_dict") else v) for k, v in s.items()}
        rows.append({"system": cond, "n": s["participants"], "success": s["success"], "median_time_s": s["median_time_s"],
                     "queries/task": s["queries_per_task"], "SUS": s["sus"]})
    if len(conds) == 2:
        both = sorted({p for p, _ in pp if all((p, c) in pp for c in conds)})
        for metric in ("time", "success"):
            x, y = ([pp[(p, c)][metric] for p in both] for c in conds)
            cmp: dict = {"participants_with_both": len(both), "conditions": conds,
                         "median_diff": statistics.median(a - b for a, b in zip(x, y)) if both else float("nan")}
            if len(both) >= u["min_pairs_for_test"] and any(a != b for a, b in zip(x, y)):
                from scipy.stats import wilcoxon

                w = wilcoxon(x, y)
                cmp.update({"wilcoxon_stat": float(w.statistic), "p": float(w.pvalue)})
            else:
                cmp["note"] = f"fewer than {u['min_pairs_for_test']} paired participants or no differences: report descriptively only"
            summary[f"comparison_{metric}"] = cmp
    write_json(out.with_suffix(".json"), summary)
    print(write_table(out, rows, ["n", "success", "median_time_s", "queries/task", "SUS"],
                      caption=f"User test: find-the-moment tasks (success = within ±{cfg['retrieval']['tolerance_sec']} s; "
                              f"median_time_s = median over all tasks pooled, failures counted as {cap:g} s; success and SUS CIs "
                              f"bootstrapped over participants; the Wilcoxon test pairs per-participant success rates and median times)"))
    print(summary.get("comparison_time", ""), summary.get("comparison_success", ""), sep="\n")
    return 0


def sus_score(row: dict) -> float:
    """Standard SUS (Brooke, 1996): odd items x-1, even items 5-x, sum x 2.5 -> 0-100."""
    vals = [float(row[f"q{i}"]) for i in range(1, 11)]
    if any(not 1 <= v <= 5 for v in vals):
        raise ValueError(f"SUS answers must be 1-5: {row}")
    return 2.5 * sum((v - 1) if i % 2 == 0 else (5 - v) for i, v in enumerate(vals))


def collect(cfg) -> int:
    """Gather every results table into ``paths.report_tables`` for the report."""
    out = _out(cfg)
    order = [("YTSeg statistics", Path(cfg["paths"]["eda"]).with_suffix(".md"))] + [(t, out / f) for t, f in (
        ("Segmentation (YTSeg test)", "segmentation_test.md"), ("Segmentation (YTSeg val)", "segmentation_val.md"),
        ("Title generation (YTSeg test)", "titles_test.md"), ("Title generation (YTSeg val)", "titles_val.md"),
        ("Retrieval + segmentation ablation (OCW test)", "retrieval_test.md"), ("Retrieval + segmentation ablation (OCW dev)", "retrieval_dev.md"),
        ("ASR noise (YTSeg test)", "asr_noise.md"), ("ASR WER per OCW lecture", "asr_ocw_wer.md"), ("User test", "user_test.md"),
        ("Error analysis", "error_analysis_test.md"))]
    lines = ["# Results tables (auto-generated by scripts/run.py stage `collect` — do not edit by hand)", ""]
    for title, p in order:
        lines += [f"## {title}", "", p.read_text().strip() if p.exists() else f"_not run yet (`{p}` missing)_", ""]
    if (agr := out / "query_agreement.json").exists():
        ag = read_json(agr)
        lines += ["## Query annotation agreement", "",
                  f"Cohen's κ ({ag['bin_sec']:g} s bins) = {ag['cohens_kappa_binned']:.2f} ({ag['kappa_band']}); mean IoU = {ag['mean_iou']['estimate']:.2f}; "
                  f"rule agreement = {ag['rule_agreement']['estimate']:.2f} over {ag['queries']} queries.", ""]
    if (ledger := out / "test_ledger.jsonl").exists():
        counts = Counter(r["experiment"] for r in read_jsonl(ledger))
        lines += ["## Test-set usage", "", ", ".join(f"{k}: evaluated {v}×" for k, v in counts.items()), ""]
    dest = Path(cfg["paths"]["report_tables"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines))
    print("->", dest)
    return 0


STAGES = {f.__name__: f for f in (prepare, eda, eval_set, transcribe, segmentation, titles, retrieval, asr_noise,
                                  error_analysis, baseline_index, user_test, collect)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--profile", help="a name under `profiles:` in the config (sets `run:` and any overrides)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    profiles = cfg.pop("profiles", None) or {}
    if args.profile:
        if args.profile not in profiles:
            raise SystemExit(f"unknown profile {args.profile!r}; choose from {list(profiles)}")
        for k, v in profiles[args.profile].items():  # section-level merge, as a user would edit the config
            cfg[k] = {**cfg[k], **v} if isinstance(v, dict) and isinstance(cfg.get(k), dict) else v
    logging.basicConfig(level=cfg["log_level"], format="%(levelname)s %(name)s: %(message)s")
    unknown = [s for s in cfg["run"] if s not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stage(s) {unknown}; choose from {list(STAGES)}")
    if not cfg["run"]:
        print(f"nothing to run: pass --profile {{{'|'.join(profiles)}}} or list stages under `run:` in the config, from {list(STAGES)}")
    if args.profile:
        log.info("profile %s: %s", args.profile, " -> ".join(cfg["run"]))
    for stage in cfg["run"]:
        log.info("=== stage %s", stage)
        if rc := STAGES[stage](cfg):
            log.error("stage %s failed (exit %d); stopping", stage, rc)
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
