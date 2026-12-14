"""Title-generation evaluation: ROUGE-L (Lin, 2004), BERTScore (Zhang et al., 2020) and the
blinded manual-rating workflow (30 sampled titles, 1-3 scale).

ROUGE-L uses Google's ``rouge-score`` (with Porter stemming, as in the literature) when it is
installed, falling back to an equivalent LCS implementation so the metric code never breaks.
BERTScore is optional and heavy (downloads a model); results are rescaled with the official
baseline so that numbers are comparable across papers.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Sequence

import numpy as np

from lecture_navigator.evaluation.stats import CI, bootstrap_ci, cohens_kappa
from lecture_navigator.utils.text import tokenize

log = logging.getLogger(__name__)


def _lcs(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l_fallback(pred: str, ref: str) -> float:
    p = tokenize(pred, remove_stopwords=False, do_stem=True, min_len=1)
    r = tokenize(ref, remove_stopwords=False, do_stem=True, min_len=1)
    lcs = _lcs(p, r)
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(p), lcs / len(r)
    return 2 * prec * rec / (prec + rec)


def rouge_l(preds: Sequence[str], refs: Sequence[str]) -> list[float]:
    """Per-example ROUGE-L F-measure."""
    try:
        from rouge_score import rouge_scorer

        sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        return [sc.score(r, p)["rougeL"].fmeasure for p, r in zip(preds, refs)]
    except ImportError:
        return [rouge_l_fallback(p, r) for p, r in zip(preds, refs)]


def bertscore(
    preds: Sequence[str], refs: Sequence[str], model_type: str = "roberta-large", batch_size: int = 64, device: str | None = None
) -> list[float]:
    """Per-example BERTScore F1 (baseline-rescaled). ``pip install -e .[eval]``.

    An empty prediction or reference scores 0.0 (no title, no credit; ~ the rescaling baseline):
    bert_score cannot encode empty strings under transformers 5, and their score is meaningless."""
    from bert_score import score

    keep = [i for i, (p, r) in enumerate(zip(preds, refs)) if p.strip() and r.strip()]
    if len(keep) < len(preds):
        log.warning("BERTScore: %d empty prediction/reference pair(s) scored 0.0", len(preds) - len(keep))
    out = [0.0] * len(preds)
    if keep:
        _, _, f = score(
            [preds[i] for i in keep], [refs[i] for i in keep], lang="en", model_type=model_type,
            rescale_with_baseline=True, batch_size=batch_size, device=device, verbose=False,
        )
        for i, x in zip(keep, f):
            out[i] = float(x)
    return out


def evaluate_titles(
    preds: Sequence[str], refs: Sequence[str], use_bertscore: bool = False, n_boot: int = 2000, seed: int = 0, **bs_kw
) -> tuple[dict[str, CI], dict[str, list[float]]]:
    if len(preds) != len(refs):
        raise ValueError("preds and refs differ in length")
    per = {"rougeL": rouge_l(preds, refs)}
    if use_bertscore:
        per["bertscore_f1"] = bertscore(preds, refs, **bs_kw)
    per["pred_len_words"] = [len(p.split()) for p in preds]
    agg = {k: bootstrap_ci(v, n_boot=n_boot, seed=seed) for k, v in per.items()}
    return agg, per


# ------------------------------------------------------------------------------------------
# manual rating (blinded)
# ------------------------------------------------------------------------------------------
RATING_GUIDE = (
    "Rate each candidate title for the segment excerpt: 3 = accurate and readable (a student "
    "would know what the segment covers); 2 = partially accurate or awkward; 1 = wrong, "
    "misleading or unreadable. Judge each candidate independently; you do not know which "
    "system produced it."
)


def make_rating_sheet(
    items: Sequence[dict], systems: Sequence[str], n: int = 30, seed: int = 13, excerpt_chars: int = 600
) -> tuple[list[dict], list[dict]]:
    """Blinded sheet + answer key.

    ``items``: dicts with ``id``, ``text``, ``reference`` and one key per system name holding
    that system's title. Candidate order (incl. the creator reference) is shuffled per item, so
    raters cannot tell systems apart. Returns (sheet_rows, key_rows).
    """
    rng = random.Random(seed)
    chosen = rng.sample(list(items), min(n, len(items)))
    sheet, key = [], []
    for it in chosen:
        cands = [(s, it[s]) for s in systems] + [("reference", it["reference"])]
        rng.shuffle(cands)
        excerpt = it["text"][:excerpt_chars] + ("…" if len(it["text"]) > excerpt_chars else "")
        for j, (system, title) in enumerate(cands):
            cid = f"{it['id']}#{j}"
            sheet.append({"candidate_id": cid, "item_id": it["id"], "segment_excerpt": excerpt, "title": title, "rating_1to3": ""})
            key.append({"candidate_id": cid, "system": system})
    return sheet, key


def score_rating_sheets(sheets: Sequence[Sequence[dict]], key: Sequence[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean rating per system (+CI); Cohen's kappa if two raters (plus exact-agreement rate).

    Ratings of the same candidate by different raters are not independent, so each candidate's
    ratings are first averaged across raters and the CI is bootstrapped over candidates (items).
    """
    sys_of = {k["candidate_id"]: k["system"] for k in key}
    by_rater = []
    for sheet in sheets:
        ratings = {}
        for row in sheet:
            v = str(row.get("rating_1to3", "")).strip()
            if v not in {"1", "2", "3"}:
                continue
            ratings[row["candidate_id"]] = int(v)
        by_rater.append(ratings)
    per_candidate: dict[str, list[int]] = {}
    for ratings in by_rater:
        for cid, v in ratings.items():
            per_candidate.setdefault(cid, []).append(v)
    per_system: dict[str, list[float]] = {}
    for cid, vs in per_candidate.items():
        per_system.setdefault(sys_of[cid], []).append(float(np.mean(vs)))
    out: dict = {s: bootstrap_ci(v, n_boot=n_boot, seed=seed).to_dict() for s, v in per_system.items()}
    if len(by_rater) == 2:
        common = sorted(set(by_rater[0]) & set(by_rater[1]))
        a = [by_rater[0][c] for c in common]
        b = [by_rater[1][c] for c in common]
        out["_agreement"] = {
            "items": len(common),
            "cohens_kappa": cohens_kappa(a, b),
            "exact_agreement": float(np.mean([x == y for x, y in zip(a, b)])) if common else float("nan"),
        }
    return out
