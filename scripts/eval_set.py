#!/usr/bin/env python
"""MIT OCW evaluation-set tooling.

    python scripts/eval_set.py init                       # write templates (manifest, query sheet)
    python scripts/eval_set.py check-licenses             # licence audit table (gate for transcription)
    python scripts/eval_set.py import-queries data/eval/queries.csv     # sheet (m:ss ok) -> queries_all.jsonl
    python scripts/eval_set.py validate                   # errors / warnings / lexical-overlap stats
    python scripts/eval_set.py split                      # 20 dev / 40 test, stratified, written ONCE
    python scripts/eval_set.py peer-sheet                 # 15 queries for the classmate, answers hidden
    python scripts/eval_set.py agreement data/eval/peer/peer_answers.csv   # Cohen's kappa, IoU, rule agreement
    python scripts/eval_set.py context q07                # print the transcript around a query's answer
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from lecture_navigator.data.eval_set import (
    LECTURE_FIELDS,
    check_licenses,
    import_queries_csv,
    load_manifest,
    load_transcripts,
    make_peer_sheet,
    peer_agreement,
    validate_queries,
    write_split,
)
from lecture_navigator.evaluation.agreement import fmt_time
from lecture_navigator.utils.io import read_jsonl, write_csv, write_json


def cmd_init(a) -> int:
    a.eval.mkdir(parents=True, exist_ok=True)
    man = a.eval / "lectures.yaml"
    if man.exists() and not a.force:
        print(f"{man} exists (use --force to overwrite)")
    else:
        example = {k: f"<{v}>" for k, v in LECTURE_FIELDS.items()}
        example["speaker_accent"] = "unknown"
        header = "# One entry per lecture. Field meanings:\n" + "".join(f"#   {k}: {v}\n" for k, v in LECTURE_FIELDS.items())
        man.write_text(header + yaml.safe_dump({"lectures": [example]}, sort_keys=False))
        print("wrote", man)
    sheet = a.eval / "queries.csv"
    if not sheet.exists() or a.force:
        write_csv(sheet, [], ["query_id", "lecture_id", "query", "answer_start", "answer_end", "query_type", "author", "notes"])
        print("wrote", sheet, "(times as m:ss or h:mm:ss; query_type = lexical|paraphrase|conceptual)")
    return 0


def cmd_check(a) -> int:
    rows, ok = check_licenses(load_manifest(a.manifest))
    w = max(len(r["lecture_id"]) for r in rows) if rows else 10
    for r in rows:
        print(f"{r['status']}  {r['lecture_id']:<{w}}  {r['license'] or '-':<18} {r['issues']}")
    write_csv(a.eval / "license_audit.csv", rows)
    print(("ALL PASS" if ok else "FAILURES PRESENT"), "->", a.eval / "license_audit.csv")
    return 0 if ok else 1


def cmd_import(a) -> int:
    rows = import_queries_csv(a.csv, a.eval / "queries_all.jsonl")
    print(f"{len(rows)} queries -> {a.eval / 'queries_all.jsonl'}")
    return 0


def _load_all(a):
    p = a.eval / "queries_all.jsonl"
    if not p.exists():
        raise SystemExit(f"{p} not found; run import-queries first")
    return read_jsonl(p)


def cmd_validate(a) -> int:
    rows = _load_all(a)
    tr = load_transcripts(a.eval / "transcripts") if (a.eval / "transcripts").exists() else {}
    lecs = load_manifest(a.manifest) if Path(a.manifest).exists() else None
    errors, warnings, stats = validate_queries(rows, tr, lecs)
    for e in errors:
        print("ERROR  ", e)
    for w in warnings:
        print("warning", w)
    write_csv(a.eval / "query_stats.csv", stats)
    ov = [s["lexical_overlap"] for s in stats if "lexical_overlap" in s]
    if ov:
        print(f"lexical overlap with answer span: mean {sum(ov) / len(ov):.2f}; >=0.8 for {sum(o >= 0.8 for o in ov)}/{len(ov)} queries")
    print(f"{len(rows)} queries, {len(errors)} errors, {len(warnings)} warnings -> {a.eval / 'query_stats.csv'}")
    return 1 if errors else 0


def cmd_split(a) -> int:
    errors, _, _ = validate_queries(_load_all(a))
    if errors:
        raise SystemExit("fix validation errors before splitting")
    dev, test = write_split(a.eval / "queries_all.jsonl", a.eval, a.n_dev, a.seed, a.force)
    print(f"dev  -> {dev} ({len(read_jsonl(dev))})\ntest -> {test} ({len(read_jsonl(test))})")
    return 0


def cmd_peer(a) -> int:
    sheet = make_peer_sheet(_load_all(a), load_manifest(a.manifest), a.eval / "peer" / "peer_sheet.csv", n=a.n)
    print(f"{len(sheet)} queries -> {a.eval / 'peer' / 'peer_sheet.csv'} (answers hidden; times as m:ss)")
    return 0


def cmd_agreement(a) -> int:
    tr = load_transcripts(a.eval / "transcripts") if (a.eval / "transcripts").exists() else {}
    rep = peer_agreement(_load_all(a), a.csv, tr, bin_sec=a.bin_sec)
    write_json("outputs/results/query_agreement.json", rep)
    print(f"queries: {rep['queries']}")
    print(f"Cohen's kappa ({rep['bin_sec']:.0f}s bins): {rep['cohens_kappa_binned']:.3f} ({rep['kappa_band']})")
    m, r = rep["mean_iou"], rep["rule_agreement"]
    print(f"mean IoU: {m['estimate']:.3f} [{m['low']:.3f}, {m['high']:.3f}]   ±15s rule agreement: {r['estimate']:.2f} [{r['low']:.2f}, {r['high']:.2f}]")
    for q in rep["per_query"]:
        if not q["rule_agree"]:
            print(f"  disagreement {q['query_id']}: IoU {q['iou']}, start diff {q['start_diff_s']:+.0f}s -> discuss and adjudicate")
    return 0


def cmd_context(a) -> int:
    rows = {r["query_id"]: r for r in _load_all(a)}
    q = rows.get(a.query_id) or sys.exit(f"unknown query {a.query_id}")
    t = load_transcripts(a.eval / "transcripts")[q["lecture_id"]]
    print(f"{q['query_id']} [{q['lecture_id']}] {q['query']!r}  answer {fmt_time(q['answer_start'])}–{fmt_time(q['answer_end'])}\n")
    for s in t.sentences:
        if q["answer_start"] - a.margin <= s.start <= q["answer_end"] + a.margin:
            mark = ">>" if q["answer_start"] <= s.start <= q["answer_end"] else "  "
            print(f"{mark} {fmt_time(s.start):>8}  {s.text}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", default="data/eval", help="root of the evaluation set")
    ap.add_argument("--manifest", help="default: <eval-dir>/lectures.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init"); p.add_argument("--force", action="store_true")  # noqa: E702
    sub.add_parser("check-licenses")
    p = sub.add_parser("import-queries"); p.add_argument("csv")  # noqa: E702
    sub.add_parser("validate")
    p = sub.add_parser("split"); p.add_argument("--n-dev", type=int, default=20); p.add_argument("--seed", type=int, default=2026); p.add_argument("--force", action="store_true")  # noqa: E702
    p = sub.add_parser("peer-sheet"); p.add_argument("--n", type=int, default=15)  # noqa: E702
    p = sub.add_parser("agreement"); p.add_argument("csv"); p.add_argument("--bin-sec", type=float, default=5.0)  # noqa: E702
    p = sub.add_parser("context"); p.add_argument("query_id"); p.add_argument("--margin", type=float, default=30)  # noqa: E702
    a = ap.parse_args(argv)
    a.eval = Path(a.eval_dir)
    a.manifest = a.manifest or str(a.eval / "lectures.yaml")
    return {
        "init": cmd_init, "check-licenses": cmd_check, "import-queries": cmd_import, "validate": cmd_validate,
        "split": cmd_split, "peer-sheet": cmd_peer, "agreement": cmd_agreement, "context": cmd_context,
    }[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
