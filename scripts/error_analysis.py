#!/usr/bin/env python
"""Error analysis for the report.

Retrieval: every top-1 miss of a system on the OCW queries, with an automatic first-pass
category and an empty ``manual_category`` column to confirm/override by hand:

  no_segment_can_hit  no segment start falls in the ±15 s window -> segmentation's fault
  near_miss           top-1 lands within 60 s of the answer but outside the tolerance
  lexical_gap         query shares < 30% of its content words with the answer span (paraphrase)
  asr_suspect         answer span contains likely mis-recognised terms (query word absent but a
                      close spelling present)
  ranking             a hit was available but ranked lower

Segmentation: near-miss share of false negatives on YTSeg (how many missed boundaries were
within ±2 sentences) per method, from the per-document CSV.

    python scripts/error_analysis.py --split dev --system "texttiling + dense"
"""

from __future__ import annotations

import argparse
import difflib
import json
from collections import Counter, defaultdict
from pathlib import Path

from lecture_navigator.data.eval_set import lexical_overlap, load_queries, load_transcripts, text_in_range
from lecture_navigator.evaluation.agreement import fmt_time
from lecture_navigator.evaluation.retrieval import is_hit
from lecture_navigator.utils.config import load_config
from lecture_navigator.utils.io import read_csv, write_csv
from lecture_navigator.utils.text import content_words


def asr_suspect(query: str, answer: str) -> list[str]:
    ans_words = set(content_words(answer))
    out = []
    for w in content_words(query):
        if len(w) >= 6 and w not in ans_words:
            close = difflib.get_close_matches(w, ans_words, n=1, cutoff=0.75)
            if close:
                out.append(f"{w}→{close[0]}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--system", help="system name as in the retrieval table (default: best MRR)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    out = Path(cfg["out_dir"])
    tol = cfg["retrieval"]["tolerance_sec"]

    summary = json.loads((out / f"retrieval_{a.split}.json").read_text())
    systems = summary["systems"]
    system = a.system or max(systems, key=lambda s: systems[s]["metrics"]["mrr"]["estimate"])
    seg_name = systems[system].get("segmenter")
    segs = {}
    seg_file = out / f"segments_{a.split}" / f"{seg_name}.json"
    if seg_file.exists():
        segs = json.loads(seg_file.read_text())

    rows = [r for r in read_csv(out / f"retrieval_{a.split}_per_query.csv") if r["system"] == system]
    queries = {q.query_id: q for q in load_queries(cfg["paths"][f"queries_{a.split}"])}
    transcripts = load_transcripts(cfg["paths"]["transcripts"])
    errors: list[dict] = []
    for r in rows:
        if float(r["hit@1"]) == 1.0:
            continue
        q = queries[r["query_id"]]
        t = transcripts[q.lecture_id]
        answer = text_in_range(t, q.answer_start, q.answer_end)
        top1 = float(r["top1_start"]) if r["top1_start"] not in ("", "None") else None
        lex = lexical_overlap(q.query, answer)
        sus = asr_suspect(q.query, answer)
        can_hit = any(is_hit(s["start"], q.answer_start, q.answer_end, tol) for s in segs.get(q.lecture_id, [])) if segs else True
        if not can_hit:
            cat = "no_segment_can_hit"
        elif top1 is not None and min(abs(top1 - q.answer_start), abs(top1 - q.answer_end)) <= 60:
            cat = "near_miss"
        elif sus:
            cat = "asr_suspect"
        elif lex < 0.3:
            cat = "lexical_gap"
        else:
            cat = "ranking"
        top_text = ""
        if top1 is not None:
            top_text = text_in_range(t, top1, top1 + 30)
        errors.append({
            "query_id": q.query_id, "lecture_id": q.lecture_id, "query": q.query,
            "answer": f"{fmt_time(q.answer_start)}–{fmt_time(q.answer_end)}",
            "top1": fmt_time(top1) if top1 is not None else "none", "first_hit_rank": r["first_hit_rank"] or "none",
            "auto_category": cat, "manual_category": "", "lexical_overlap": round(lex, 2), "asr_suspects": "; ".join(sus),
            "answer_excerpt": answer[:300], "top1_excerpt": top_text[:300],
        })
    write_csv(out / f"error_analysis_{a.split}.csv", errors)
    counts = Counter(e["auto_category"] for e in errors)
    lines = [f"# Error analysis — {system} ({a.split})", "",
             f"{len(errors)} top-1 misses out of {len(rows)} queries.", "",
             "| category | count |", "|---|---|"] + [f"| {k} | {v} |" for k, v in counts.most_common()]
    lines += ["", "## Examples", ""]
    for category in counts:
        for ex in [x for x in errors if x["auto_category"] == category][:2]:
            lines += [f"**{category}** — `{ex['query_id']}` “{ex['query']}” (answer {ex['answer']}, top-1 {ex['top1']})", "",
                      f"> answer: {str(ex['answer_excerpt'])[:200]}…", ">", f"> top-1: {str(ex['top1_excerpt'])[:200]}…", ""]

    seg_csv = out / "segmentation_test_per_doc.csv"
    if not seg_csv.exists():
        seg_csv = out / "segmentation_val_per_doc.csv"
    if seg_csv.exists():
        agg: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        for d in read_csv(seg_csv):
            x = agg[d["system"]]
            x[0] += int(d["fn"])
            x[1] += int(d["tp_tol"]) - int(d["tp"])
            x[2] += int(d["fp"])
        lines += ["## Segmentation: missed boundaries that were near misses (±2 sentences)", "", "| method | missed | near misses | share |", "|---|---|---|---|"]
        for m, (fn, near, _) in agg.items():
            lines.append(f"| {m} | {fn} | {near} | {near / fn:.0%} |" if fn else f"| {m} | 0 | 0 | – |")
    (out / f"error_analysis_{a.split}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))
    print(f"-> {out / f'error_analysis_{a.split}.md'} and .csv (fill in manual_category)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
