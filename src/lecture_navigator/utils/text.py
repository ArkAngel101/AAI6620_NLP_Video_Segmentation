"""Text normalisation and tokenisation shared by the lexical baselines (BM25, keyword search,
TextTiling, TF-IDF titles) so that every lexical method sees the *same* tokens.

Stemming uses NLTK's Porter stemmer when NLTK is installed (it is a core dependency); the
fallback is the identity, which is logged once so results are never silently inconsistent.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from functools import lru_cache

log = logging.getLogger(__name__)

# Compact English stop list (SMART/NLTK overlap) + spoken-lecture fillers that carry no topic
# signal in ASR transcripts ("um", "uh", "okay", "gonna").
STOPWORDS: frozenset[str] = frozenset(
    """
    a about above after again against all am an and any are aren't as at be because been before
    being below between both but by can can't cannot could couldn't did didn't do does doesn't
    doing don't down during each few for from further had hadn't has hasn't have haven't having
    he he'd he'll he's her here here's hers herself him himself his how how's i i'd i'll i'm i've
    if in into is isn't it it's its itself let's me more most mustn't my myself no nor not of off
    on once only or other ought our ours ourselves out over own same shan't she she'd she'll she's
    should shouldn't so some such than that that's the their theirs them themselves then there
    there's these they they'd they'll they're they've this those through to too under until up
    very was wasn't we we'd we'll we're we've were weren't what what's when when's where where's
    which while who who's whom why why's will with won't would wouldn't you you'd you'll you're
    you've your yours yourself yourselves
    um uh uhm hmm mm okay ok yeah yes right so well like just really actually basically gonna
    wanna gotta kind sort thing things lot also get got going go know mean see say said let us
    one two now way want need
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_WARNED = False


def normalize(text: str) -> str:
    """Lowercase, strip accents, unify apostrophes."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.replace("’", "'").replace("`", "'").lower()


@lru_cache(maxsize=1)
def _stemmer():
    global _WARNED
    try:
        from nltk.stem import PorterStemmer

        return PorterStemmer().stem
    except ImportError:  # pragma: no cover - nltk is a core dep
        if not _WARNED:
            log.warning("nltk not installed: lexical baselines run WITHOUT stemming")
            _WARNED = True
        return lambda w: w


@lru_cache(maxsize=200_000)
def stem(word: str) -> str:
    return _stemmer()(word)


def tokenize(
    text: str, *, remove_stopwords: bool = True, do_stem: bool = True, min_len: int = 2
) -> list[str]:
    """Lowercased word tokens; optional stop-word removal and Porter stemming."""
    toks = _TOKEN_RE.findall(normalize(text))
    out = []
    for t in toks:
        if t.endswith("'s"):
            t = t[:-2]
        if len(t) < min_len and not t.isdigit():
            continue
        if remove_stopwords and t in STOPWORDS:
            continue
        out.append(stem(t) if do_stem else t)
    return out


def content_words(text: str) -> list[str]:
    """Unstemmed, de-duplicated content words in order of first appearance."""
    seen: dict[str, None] = {}
    for t in tokenize(text, remove_stopwords=True, do_stem=False):
        seen.setdefault(t, None)
    return list(seen)
