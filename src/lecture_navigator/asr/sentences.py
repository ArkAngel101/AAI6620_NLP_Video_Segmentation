"""Word-level ASR output -> timestamped sentences (``schemas.Sentence``).

Whisper emits punctuation, so sentence ends are taken from terminal punctuation, guarded
against abbreviations ("e.g.", "Dr.") and decimals ("3.5"). Because lecturers often speak in
run-ons that Whisper leaves unpunctuated, two safety valves force a split:
  * a silence of at least ``pause_split`` seconds after >= ``min_words`` words;
  * a sentence longer than ``max_duration`` seconds or ``max_words`` words.
Without these, one 90-second "sentence" would make a segment boundary land 90 s off.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from lecture_navigator.schemas import Sentence

ABBREVIATIONS = frozenset(
    "e.g i.e vs mr mrs ms dr prof sr jr st fig eq eqs approx al cf resp dept univ".split()
)
# abbreviations that are also ordinary sentence-final words: an end unless context says otherwise
# ("No. 5" / "etc. and" are not ends; "the answer is no. Next ..." / "... etc. Then ..." are)
AMBIGUOUS = frozenset({"no", "etc"})
_END_RE = re.compile(r"[.!?]+[\"')\]]*$")
_INITIALISM = re.compile(r"^[a-z]{1,2}(\.[a-z]{1,2})+$")  # "u.s", "a.m", "ph.d" (trailing dot stripped)
_DEC_HEAD = re.compile(r"\d\.$")


@dataclass
class Word:
    text: str
    start: float
    end: float


def _is_sentence_end(token: str, next_token: str | None) -> bool:
    t = token.strip()
    if not _END_RE.search(t):
        return False
    core = t.rstrip(".!?\"')]").lower().lstrip("(\"'")
    nt = next_token.strip() if next_token is not None else ""
    if t.endswith("."):
        if core in ABBREVIATIONS or (len(core) == 1 and core.isalpha()) or _INITIALISM.match(core):
            return False  # "Dr." / "e.g." / initials "J." / "U.S."
        if core in AMBIGUOUS and nt and not nt[:1].isupper():
            return False  # "No. 5", "etc. and so on"
        # "3." + "5": the split tokens of a decimal. A next token that starts with a space is a
        # new word (faster-whisper convention), so "1995." + " 2000" is a real sentence end.
        if nt[:1].isdigit() and core[-1:].isdigit() and not (next_token or "")[:1].isspace():
            return False
    return True


def words_to_sentences(
    words: list[Word],
    pause_split: float = 1.5,
    max_duration: float = 30.0,
    max_words: int = 60,
    min_words: int = 4,
) -> list[Sentence]:
    out: list[Sentence] = []
    cur: list[Word] = []

    def flush():
        if cur:
            parts: list[str] = []
            for w in cur:
                piece = w.text.strip()
                if not piece:
                    continue
                # Whisper marks a continuation of the previous word by NO leading space: rejoin
                # a decimal split across tokens (" 3." + "5" -> "3.5") but not "1995." + " 2000"
                if parts and not w.text[:1].isspace() and _DEC_HEAD.search(parts[-1]) and piece[:1].isdigit():
                    parts[-1] += piece
                else:
                    parts.append(piece)
            text = " ".join(parts)
            text = re.sub(r"\s+([,.!?;:])", r"\1", text)
            if text:
                out.append(Sentence(text=text, start=round(cur[0].start, 3), end=round(cur[-1].end, 3)))
            cur.clear()

    for i, w in enumerate(words):
        if not w.text.strip():
            continue
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if _is_sentence_end(w.text, nxt.text if nxt else None):
            flush()
            continue
        if nxt is not None:
            gap = nxt.start - w.end
            dur = w.end - cur[0].start
            if (gap >= pause_split and len(cur) >= min_words) or dur >= max_duration or len(cur) >= max_words:
                flush()
    flush()
    return out


def text_to_sentences(text: str) -> list[str]:
    """Plain-text sentence splitter (no timing) for reference transcripts. Uses NLTK Punkt when
    its model is available, else the same rule-based splitter as above."""
    try:
        import nltk

        return [s for s in nltk.sent_tokenize(text) if s.strip()]
    except (ImportError, LookupError):
        toks = text.split()
        sents, cur = [], []
        for i, t in enumerate(toks):
            cur.append(t)
            # whitespace-split tokens are always separate words: give the next one a leading
            # space so the decimal guard reads "1995." + "2000" as a sentence end, not "3.5"
            if _is_sentence_end(t, " " + toks[i + 1] if i + 1 < len(toks) else None):
                sents.append(" ".join(cur))
                cur = []
        if cur:
            sents.append(" ".join(cur))
        return sents
