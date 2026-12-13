"""Word error rate.

``normalize_for_wer`` follows the spirit of Whisper's English normaliser (lowercase, strip
punctuation, expand a few contractions, drop fillers) so that WER reflects recognition errors,
not formatting differences between YouTube captions and Whisper output. Report which
normalisation was used -- WER numbers are not comparable across normalisers.

The edit distance uses ``jiwer`` (C-backed, gives S/D/I) when installed; otherwise a
vectorised NumPy Levenshtein that handles 10k x 10k-word transcripts in about a second.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass

import numpy as np

FILLERS = frozenset({"um", "uh", "uhm", "erm", "hmm", "mm", "mhm", "ah"})
CONTRACTIONS = {
    "won't": "will not", "can't": "can not", "cannot": "can not", "n't": " not", "'re": " are",
    "'ve": " have", "'ll": " will", "'m": " am", "'d": " would",
}
_PUNCT_RE = re.compile(r"[^\w\s']")
_WS_RE = re.compile(r"\s+")


def normalize_for_wer(text: str, drop_fillers: bool = True) -> list[str]:
    t = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    t = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", t)  # [music], (laughter)
    for k, v in CONTRACTIONS.items():
        t = t.replace(k, v)
    t = t.replace("%", " percent ").replace("&", " and ")
    t = _PUNCT_RE.sub(" ", t).replace("'", "")
    toks = _WS_RE.sub(" ", t).strip().split()
    if drop_fillers:
        toks = [w for w in toks if w not in FILLERS]
    return toks


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Levenshtein distance over tokens; O(len(ref) * len(hyp)) time, O(len(hyp)) memory."""
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    vocab: dict[str, int] = {}
    r = np.array([vocab.setdefault(w, len(vocab)) for w in ref])
    h = np.array([vocab.setdefault(w, len(vocab)) for w in hyp])
    m = h.size
    idx = np.arange(m + 1)
    prev = idx.copy()
    for i in range(1, r.size + 1):
        sub = prev[:-1] + (h != r[i - 1])
        dele = prev[1:] + 1
        tmp = np.empty(m + 1, dtype=np.int64)
        tmp[0] = i
        tmp[1:] = np.minimum(sub, dele)
        # insertions: cur[j] = min_k<=j (tmp[k] + j - k)  -> running minimum of tmp - idx
        prev = np.minimum.accumulate(tmp - idx) + idx
    return int(prev[-1])


@dataclass
class WERResult:
    wer: float
    ref_words: int
    hyp_words: int
    errors: int
    substitutions: int | None = None
    deletions: int | None = None
    insertions: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def wer(reference: str, hypothesis: str, normalize: bool = True) -> WERResult:
    ref = normalize_for_wer(reference) if normalize else reference.split()
    hyp = normalize_for_wer(hypothesis) if normalize else hypothesis.split()
    if not ref:
        return WERResult(float("nan") if hyp else 0.0, 0, len(hyp), len(hyp))
    try:
        import jiwer

        o = jiwer.process_words(" ".join(ref), " ".join(hyp))
        errs = o.substitutions + o.deletions + o.insertions
        return WERResult(errs / len(ref), len(ref), len(hyp), errs, o.substitutions, o.deletions, o.insertions)
    except ImportError:
        e = edit_distance(ref, hyp)
        return WERResult(e / len(ref), len(ref), len(hyp), e)


def corpus_wer(results: list[WERResult]) -> float:
    """Total errors / total reference words (NOT the mean of per-document WERs)."""
    n = sum(r.ref_words for r in results)
    return sum(r.errors for r in results) / n if n else float("nan")
