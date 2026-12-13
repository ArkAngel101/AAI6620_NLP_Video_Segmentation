"""Render result dicts as report-ready tables (Markdown, CSV, LaTeX).

Cells holding a CI (``stats.CI`` or its dict form) render as ``0.512 [0.43, 0.59]``; the best
value per column is bolded, respecting metric direction (Pk / WindowDiff / latency: lower is
better).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

from lecture_navigator.evaluation.stats import CI

LOWER_IS_BETTER = ("pk", "windowdiff", "wd", "latency", "wer", "time")
NEVER_BOLD = ("segs/doc", "words", "segments", "queries", "n", "docs", "ceiling")


def _point(v) -> float | None:
    if isinstance(v, CI):
        return v.estimate
    if isinstance(v, dict) and "estimate" in v:
        return v["estimate"]
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return None


def fmt_cell(v, digits: int = 3, ci: bool = True) -> str:
    if v is None:
        return "–"
    if isinstance(v, dict) and "estimate" in v:
        v = CI(**{k: v[k] for k in ("estimate", "low", "high", "n")})
    if isinstance(v, CI):
        if math.isnan(v.estimate):
            return "–"
        return v.fmt(digits) if ci else f"{v.estimate:.{digits}f}"
    if isinstance(v, float):
        return "–" if math.isnan(v) else f"{v:.{digits}f}"
    return str(v)


def _best(rows: Sequence[dict], col: str) -> float | None:
    if col in NEVER_BOLD:
        return None
    vals = [p for r in rows if (p := _point(r.get(col))) is not None and not math.isnan(p)]
    if len(vals) < 2:
        return None
    lower = any(t in col.lower() for t in LOWER_IS_BETTER)
    return min(vals) if lower else max(vals)


def to_markdown(rows: Sequence[dict], columns: Sequence[str], label_col: str = "system", digits: int = 3, bold_best: bool = True, headers: dict | None = None) -> str:
    headers = headers or {}
    head = [headers.get(label_col, label_col)] + [headers.get(c, c) for c in columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    best = {c: _best(rows, c) for c in columns} if bold_best else {}
    for r in rows:
        cells = [str(r.get(label_col, ""))]
        for c in columns:
            s = fmt_cell(r.get(c), digits)
            p, b = _point(r.get(c)), best.get(c)
            if bold_best and b is not None and p is not None and abs(p - b) < 1e-12:
                s = f"**{s}**"
            cells.append(s)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def to_latex(rows: Sequence[dict], columns: Sequence[str], label_col: str = "system", digits: int = 3, caption: str = "", label: str = "") -> str:
    best = {c: _best(rows, c) for c in columns}
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")  # noqa: E731
    out = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{l" + "c" * len(columns) + "}", r"\toprule"]
    out.append(" & ".join([esc(label_col)] + [esc(c) for c in columns]) + r" \\")
    out.append(r"\midrule")
    for r in rows:
        cells = [esc(r.get(label_col, ""))]
        for c in columns:
            s = fmt_cell(r.get(c), digits).replace("–", "--")
            p, b = _point(r.get(c)), best.get(c)
            if b is not None and p is not None and abs(p - b) < 1e-12:
                s = r"\textbf{" + s + "}"
            cells.append(s)
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    if caption:
        out.append(r"\caption{" + esc(caption) + "}")
    if label:
        out.append(r"\label{" + label + "}")
    out.append(r"\end{table}")
    return "\n".join(out) + "\n"


def write_table(path_stem: str | Path, rows: Sequence[dict], columns: Sequence[str], label_col: str = "system", caption: str = "", **kw) -> str:
    """Write ``<stem>.md``, ``<stem>.csv`` (point estimates + CI bounds) and ``<stem>.tex``."""
    from lecture_navigator.utils.io import write_csv

    stem = Path(path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    md = to_markdown(rows, columns, label_col, **kw)
    stem.with_suffix(".md").write_text((f"**{caption}**\n\n" if caption else "") + md)
    flat = []
    for r in rows:
        d = {label_col: r.get(label_col)}
        for c in columns:
            v = r.get(c)
            if isinstance(v, CI):
                v = v.to_dict()
            if isinstance(v, dict) and "estimate" in v:
                d[c], d[f"{c}_low"], d[f"{c}_high"] = v["estimate"], v["low"], v["high"]
            else:
                d[c] = v
        flat.append(d)
    write_csv(stem.with_suffix(".csv"), flat)
    stem.with_suffix(".tex").write_text(to_latex(rows, columns, label_col, caption=caption, label=f"tab:{stem.name}"))
    return md
