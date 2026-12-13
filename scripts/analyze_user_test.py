#!/usr/bin/env python
"""Analyse user-test logs exported by the plugin (usertest_<participant>_<condition>.json)
and an optional SUS questionnaire CSV.

    python scripts/analyze_user_test.py data/usertest/*.json --sus data/usertest/sus.csv

SUS CSV columns: participant, condition, q1..q10 (1-5 Likert). Standard SUS scoring
(Brooke, 1996): odd items (x-1), even items (5-x), sum x 2.5 -> 0-100.

Reports per condition: task success rate, time-on-task for successful tasks, queries per task,
and a within-participant comparison (Wilcoxon signed-rank on per-participant medians; with
5-8 participants this is descriptive evidence, and the report should say so).
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from lecture_navigator.evaluation.stats import bootstrap_ci
from lecture_navigator.evaluation.tables import write_table
from lecture_navigator.utils.io import read_csv, write_json


def sus_score(row: dict) -> float:
    vals = [float(row[f"q{i}"]) for i in range(1, 11)]
    if any(not 1 <= v <= 5 for v in vals):
        raise ValueError(f"SUS answers must be 1-5: {row}")
    return 2.5 * sum((v - 1) if i % 2 == 0 else (5 - v) for i, v in enumerate(vals))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--sus")
    ap.add_argument("--out", default="outputs/results/user_test")
    a = ap.parse_args(argv)

    tasks = []
    for p in a.logs:
        d = json.loads(Path(p).read_text())
        for r in d["results"]:
            tasks.append({**r, "participant": d["participant"], "condition": d["condition"]})
    if not tasks:
        raise SystemExit("no task results in the logs")

    by_cond = defaultdict(list)
    for t in tasks:
        by_cond[t["condition"]].append(t)
    sus = defaultdict(list)
    if a.sus:
        for row in read_csv(a.sus):
            sus[row["condition"]].append(sus_score(row))

    rows, summary = [], {}
    for cond, ts in sorted(by_cond.items()):
        ok_times = [t["seconds"] for t in ts if t["success"]]
        s = {
            "participants": len({t["participant"] for t in ts}),
            "tasks": len(ts),
            "success": bootstrap_ci([float(t["success"]) for t in ts], n_boot=5000),
            "median_time_s": statistics.median(ok_times) if ok_times else float("nan"),
            "queries_per_task": statistics.mean(t["queries"] for t in ts),
            "sus": bootstrap_ci(sus[cond], n_boot=5000) if sus.get(cond) else None,
        }
        summary[cond] = {k: (v.to_dict() if hasattr(v, "to_dict") else v) for k, v in s.items()}
        rows.append({"system": cond, "n": s["participants"], "success": s["success"], "median_time_s": s["median_time_s"], "queries/task": s["queries_per_task"], "SUS": s["sus"]})

    # within-participant comparison of median time (successful tasks) between the two conditions
    conds = sorted(by_cond)
    if len(conds) == 2:
        per: defaultdict[str, dict[str, list[float]]] = defaultdict(dict)
        for t in tasks:
            if t["success"]:
                per[t["participant"]].setdefault(t["condition"], []).append(t["seconds"])
        paired = [(statistics.median(v[conds[0]]), statistics.median(v[conds[1]])) for v in per.values() if all(c in v for c in conds)]
        cmp = {"participants_with_both": len(paired), "conditions": conds}
        if len(paired) >= 5:
            from scipy.stats import wilcoxon

            res = wilcoxon([x for x, _ in paired], [y for _, y in paired])
            cmp.update({"wilcoxon_stat": float(res.statistic), "p": float(res.pvalue)})
        else:
            cmp["note"] = "fewer than 5 paired participants: report descriptively only"
        summary["comparison_time"] = cmp

    write_json(Path(a.out).with_suffix(".json"), summary)
    md = write_table(a.out, rows, ["n", "success", "median_time_s", "queries/task", "SUS"], caption="User test: find-the-moment tasks (success = within ±15 s)")
    print(md)
    print(summary.get("comparison_time", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
