"""Inter-annotator agreement for the query set's answer ranges.

Cohen's kappa needs categorical labels on shared items, but an annotation here is a time
*range*. We therefore report three complementary numbers for the 15 double-annotated queries:

1. **Cohen's kappa on a discretised timeline** -- each lecture is cut into ``bin_sec`` bins
   (default 5 s) and each annotator labels every bin "inside answer" / "outside". Kappa corrects
   for the overwhelming "outside" majority that would make raw agreement meaningless.
2. **Temporal IoU** between the two ranges, per query (mean + CI).
3. **Rule agreement** -- would annotator B's start time count as a hit under the +/-15 s rule
   applied to annotator A's range (and vice versa)? This is the agreement that actually matters
   for the Hit@k metrics.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from lecture_navigator.evaluation.retrieval import is_hit
from lecture_navigator.evaluation.stats import bootstrap_ci, cohens_kappa, kappa_label

_TIME_RE = re.compile(r"^\s*(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)\s*$")


def parse_time(v) -> float:
    """Seconds from ``123.4`` / ``"123.4"`` / ``"2:03"`` / ``"1:02:03"``."""
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if not s:
        raise ValueError("empty time")
    m = _TIME_RE.match(s)
    if m:
        h, mnt, sec = m.groups()
        return int(h or 0) * 3600 + int(mnt) * 60 + float(sec)
    return float(s)


def fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    h, rem = divmod(int(round(sec)), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def temporal_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else float(a == b)


def binned_labels(rng: tuple[float, float], duration: float, bin_sec: float) -> list[int]:
    n = int(np.ceil(duration / bin_sec))
    centers = (np.arange(n) + 0.5) * bin_sec
    return [int(rng[0] <= c <= rng[1]) for c in centers]


def agreement_report(
    pairs: Sequence[dict],
    durations: dict[str, float],
    bin_sec: float = 5.0,
    tolerance: float = 15.0,
    n_boot: int = 5000,
) -> dict:
    """``pairs``: dicts with query_id, lecture_id, a_start, a_end, b_start, b_end (seconds)."""
    la, lb, ious, rule, per = [], [], [], [], []
    for p in pairs:
        a = (float(p["a_start"]), float(p["a_end"]))
        b = (float(p["b_start"]), float(p["b_end"]))
        dur = durations.get(p["lecture_id"]) or max(a[1], b[1]) + 60
        xa, xb = binned_labels(a, dur, bin_sec), binned_labels(b, dur, bin_sec)
        la += xa
        lb += xb
        iou = temporal_iou(a, b)
        r = float(is_hit(b[0], *a, tolerance) and is_hit(a[0], *b, tolerance))
        ious.append(iou)
        rule.append(r)
        per.append({
            "query_id": p["query_id"], "iou": round(iou, 3), "start_diff_s": round(b[0] - a[0], 1),
            "kappa": round(cohens_kappa(xa, xb), 3), "rule_agree": bool(r),
        })
    k = cohens_kappa(la, lb) if la else float("nan")
    return {
        "queries": len(pairs),
        "bin_sec": bin_sec,
        "cohens_kappa_binned": k,
        "kappa_band": kappa_label(k),
        "mean_iou": bootstrap_ci(ious, n_boot=n_boot).to_dict(),
        "rule_agreement": bootstrap_ci(rule, n_boot=n_boot).to_dict(),
        "per_query": per,
    }
