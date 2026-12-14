"""MIT OpenCourseWare evaluation set: lecture manifest, licence audit, query authoring support,
validation, the dev/test split and peer-annotation agreement.

Files (all under ``data/eval/``):

    lectures.yaml               manifest: one entry per lecture (see LECTURE_FIELDS)
    transcripts/<id>.json       schemas.Transcript (written by the `transcribe` stage of scripts/run.py)
    queries_all.jsonl           all queries (172 in the frozen set)
    queries_{dev,test}.jsonl    the split, 50 dev / 122 test (written ONCE by ``split``; never re-split)
    peer/peer_sheet.csv         15 queries for the second annotator, answers hidden
    peer/peer_answers.csv       the same sheet, filled in by the classmate

The proposal's integrity rules are enforced in code: OCW lectures must carry a recorded
Creative Commons licence check; the split refuses to overwrite an existing test split; queries
whose wording is copied from the transcript are flagged (they inflate keyword/BM25 baselines).
"""

from __future__ import annotations

import datetime as dt
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from lecture_navigator.evaluation.agreement import agreement_report, fmt_time, parse_time
from lecture_navigator.evaluation.retrieval import Query
from lecture_navigator.schemas import Transcript
from lecture_navigator.utils.io import read_csv, read_json, read_jsonl, write_csv, write_jsonl
from lecture_navigator.utils.text import content_words, tokenize

ALLOWED_LICENSES = ("CC BY", "CC BY-SA", "CC BY-NC", "CC BY-NC-SA", "CC0")
LECTURE_FIELDS = {
    "lecture_id": "short unique id, e.g. 6.006-f20-lec05",
    "course": "e.g. 6.006 Introduction to Algorithms (Fall 2020)",
    "title": "lecture title as listed on OCW",
    "lecturer": "name as listed on OCW",
    "domain": "cs | statistics",
    "ocw_url": "OCW lecture page (evidence of the licence)",
    "video_url": "what the plugin plays: YouTube watch URL or a direct .mp4",
    "download_url": "direct media file for transcription (OCW/Internet Archive .mp4), optional if audio_path given",
    "audio_path": "local media path (alternative to download_url)",
    "license": "exact licence string from the OCW page, e.g. 'CC BY-NC-SA 4.0'",
    "license_evidence_url": "URL where the licence is stated (usually ocw_url or the course home page)",
    "license_checked_by": "who checked",
    "license_checked_on": "YYYY-MM-DD",
    "speaker_accent": "OPTIONAL, only if publicly self-described; otherwise 'unknown'",
    "reference_transcript": "OPTIONAL path to OCW's own transcript (.txt/.srt/.vtt/.pdf) for WER",
}


# --------------------------------------------------------------------------------------------
# manifest + licence audit
# --------------------------------------------------------------------------------------------
@dataclass
class Lecture:
    lecture_id: str
    course: str = ""
    title: str = ""
    lecturer: str = ""
    domain: str = ""
    ocw_url: str = ""
    video_url: str = ""
    download_url: str = ""
    audio_path: str = ""
    license: str = ""
    license_evidence_url: str = ""
    license_checked_by: str = ""
    license_checked_on: str = ""
    speaker_accent: str = "unknown"
    reference_transcript: str = ""
    notes: str = ""
    extra: dict = field(default_factory=dict)


def load_manifest(path: str | Path = "data/eval/lectures.yaml") -> list[Lecture]:
    data = yaml.safe_load(Path(path).read_text()) or {}
    rows = data.get("lectures", data) if isinstance(data, dict) else data
    out = []
    known = set(Lecture.__dataclass_fields__) - {"extra"}
    for r in rows:
        out.append(Lecture(**{k: ("" if v is None else v) for k, v in r.items() if k in known}, extra={k: v for k, v in r.items() if k not in known}))
    ids = [lec.lecture_id for lec in out]
    dup = [i for i, c in Counter(ids).items() if c > 1]
    if dup:
        raise ValueError(f"duplicate lecture_id(s) in manifest: {dup}")
    return out


def _canon_license(s: str) -> str:
    s = s.upper().replace("CREATIVE COMMONS", "CC").replace("ATTRIBUTION", "BY")
    # drop qualifiers that don't change the terms ("4.0 International", "3.0 Unported", "License")
    s = re.sub(r"\b(INTERNATIONAL|UNPORTED|UNIVERSAL|GENERIC|PUBLIC|LICEN[CS]E)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"[\s-]+\d+(\.\d+)?$", "", s)  # drop the version ("4.0"), but keep "CC0"


def check_licenses(lectures: list[Lecture]) -> tuple[list[dict], bool]:
    """Audit table + overall pass flag. A lecture passes only with an allowed CC licence AND a
    recorded evidence URL, checker and date (so the check is reproducible by a grader)."""
    rows, ok_all = [], True
    for lec in lectures:
        problems = []
        lic = _canon_license(lec.license or "")
        if not lic:
            problems.append("licence missing")
        elif lic not in {_canon_license(a) for a in ALLOWED_LICENSES}:
            problems.append(f"licence {lec.license!r} not in allowed set")
        if "ND" in lic:
            problems.append("NoDerivatives: transcripts/segments are derivatives")
        if not lec.license_evidence_url:
            problems.append("no evidence URL")
        if not lec.license_checked_by or not lec.license_checked_on:
            problems.append("checker/date not recorded")
        else:
            try:
                dt.date.fromisoformat(str(lec.license_checked_on))
            except ValueError:
                problems.append("license_checked_on is not YYYY-MM-DD")
        if not (lec.download_url or lec.audio_path):
            problems.append("no media source (download_url or audio_path)")
        if not lec.video_url:
            problems.append("no video_url for the player")
        ok = not [p for p in problems if not p.startswith("no media") and not p.startswith("no video_url")]
        ok_all &= ok
        rows.append({"lecture_id": lec.lecture_id, "license": lec.license, "status": "PASS" if ok else "FAIL", "issues": "; ".join(problems)})
    return rows, ok_all


# --------------------------------------------------------------------------------------------
# transcripts
# --------------------------------------------------------------------------------------------
def load_transcripts(directory: str | Path = "data/eval/transcripts") -> dict[str, Transcript]:
    out = {}
    for p in sorted(Path(directory).glob("[!_]*.json")):  # skips _transcription_log.json
        t = Transcript(**read_json(p))
        out[t.lecture_id] = t
    return out


def duration_of(t: Transcript) -> float:
    return t.sentences[-1].end if t.sentences else 0.0


def text_in_range(t: Transcript, start: float, end: float) -> str:
    return " ".join(s.text for s in t.sentences if s.end > start and s.start < end)


# --------------------------------------------------------------------------------------------
# queries
# --------------------------------------------------------------------------------------------
def import_queries_csv(csv_path: str | Path, out_path: str | Path) -> list[dict]:
    """Sheet (query_id, lecture_id, query, answer_start, answer_end[, author, notes]) with times as
    seconds or m:ss / h:mm:ss -> canonical JSONL with float seconds."""
    rows = []
    for i, r in enumerate(read_csv(csv_path), 2):
        if not (r.get("query") or "").strip():
            continue
        try:
            row = {
                "query_id": r["query_id"].strip(),
                "lecture_id": r["lecture_id"].strip(),
                "query": " ".join(r["query"].split()),
                "answer_start": parse_time(r["answer_start"]),
                "answer_end": parse_time(r["answer_end"]),
            }
        except (KeyError, ValueError) as e:
            raise ValueError(f"{csv_path}:{i}: {e}") from e
        for k in ("author", "notes", "query_type"):
            if r.get(k):
                row[k] = r[k].strip()
        rows.append(row)
    write_jsonl(out_path, rows)
    return rows


def lexical_overlap(query: str, answer_text: str) -> float:
    """Fraction of the query's (stemmed) content words that appear in the answer span."""
    q = set(tokenize(query))
    if not q:
        return 0.0
    return len(q & set(tokenize(answer_text))) / len(q)


QUERY_TYPES = ("lexical", "paraphrase", "conceptual")


def validate_queries(rows: list[dict], transcripts: dict[str, Transcript] | None = None, lectures: list[Lecture] | None = None) -> tuple[list[str], list[str], list[dict]]:
    """Returns (errors, warnings, per-query stats). Errors must be fixed before evaluation."""
    errors, warnings, stats = [], [], []
    ids = Counter(r.get("query_id") for r in rows)
    for qid, c in ids.items():
        if c > 1:
            errors.append(f"duplicate query_id {qid!r} ({c}x)")
    texts = Counter(" ".join(content_words(r.get("query", ""))) for r in rows)
    known_lectures = set(transcripts or {}) | {lec.lecture_id for lec in (lectures or [])}
    per_lecture = Counter(r.get("lecture_id") for r in rows)
    for r in rows:
        qid = r.get("query_id", "?")
        try:
            q = Query.from_dict(r)
        except (KeyError, TypeError, ValueError) as e:
            errors.append(f"{qid}: malformed ({e})")
            continue
        if known_lectures and q.lecture_id not in known_lectures:
            errors.append(f"{qid}: unknown lecture_id {q.lecture_id!r}")
        qtype = (r.get("query_type") or "").strip()
        if qtype and qtype not in QUERY_TYPES:
            errors.append(f"{qid}: query_type {qtype!r} must be one of {', '.join(QUERY_TYPES)}")
        if not (0 <= q.answer_start < q.answer_end):
            errors.append(f"{qid}: need 0 <= answer_start < answer_end (got {q.answer_start}, {q.answer_end})")
        span = q.answer_end - q.answer_start
        if 0 < span < 10:
            warnings.append(f"{qid}: answer span only {span:.0f}s -- is the range complete?")
        if span > 600:
            warnings.append(f"{qid}: answer span {span / 60:.1f} min -- too broad for a +/-15 s rule to be meaningful")
        if len(q.query.split()) < 3:
            warnings.append(f"{qid}: very short query {q.query!r} -- students type questions, not single keywords")
        if texts[" ".join(content_words(q.query))] > 1:
            warnings.append(f"{qid}: near-duplicate of another query")
        st = {"query_id": qid, "lecture_id": q.lecture_id, "span_s": round(span, 1), "n_words": len(q.query.split()), "query_type": qtype}
        t = (transcripts or {}).get(q.lecture_id)
        if t:
            dur = duration_of(t)
            if q.answer_end > dur + 5:
                errors.append(f"{qid}: answer_end {fmt_time(q.answer_end)} beyond lecture end {fmt_time(dur)}")
            ans = text_in_range(t, q.answer_start, q.answer_end)
            ov = lexical_overlap(q.query, ans)
            st["lexical_overlap"] = round(ov, 2)
            phrase = " ".join(q.query.lower().split())
            if len(phrase.split()) >= 4 and phrase in " ".join(s.text.lower() for s in t.sentences):
                warnings.append(f"{qid}: query is a verbatim transcript phrase -- rewrite as a paraphrase")
        stats.append(st)
    if per_lecture:
        lo, hi = min(per_lecture.values()), max(per_lecture.values())
        if hi > 3 * max(lo, 1):
            warnings.append(f"unbalanced queries per lecture: {dict(per_lecture)}")
    ovs = [s["lexical_overlap"] for s in stats if "lexical_overlap" in s]
    if ovs and sum(o >= 0.8 for o in ovs) / len(ovs) > 0.5:
        warnings.append(
            f"{sum(o >= 0.8 for o in ovs)}/{len(ovs)} queries reuse >=80% of their words from the answer "
            "span; the set will favour keyword/BM25 over dense retrieval. Aim for a mix of lexical and paraphrased queries."
        )
    return errors, warnings, stats


def split_queries(rows: list[dict], n_dev: int = 20, seed: int = 2026) -> tuple[list[dict], list[dict]]:
    """Stratified by lecture: each lecture contributes ~n_dev/N to dev, the rest to test."""
    if n_dev >= len(rows):
        raise ValueError(f"n_dev={n_dev} but only {len(rows)} queries")
    rng = random.Random(seed)
    by_lec: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["query_id"]):
        by_lec[r["lecture_id"]].append(r)
    for v in by_lec.values():
        rng.shuffle(v)
    frac = n_dev / len(rows)
    quota = {lid: frac * len(v) for lid, v in by_lec.items()}
    take = {lid: int(q) for lid, q in quota.items()}
    # largest-remainder to hit n_dev exactly
    for lid in sorted(quota, key=lambda k: quota[k] - take[k], reverse=True)[: n_dev - sum(take.values())]:
        take[lid] += 1
    dev, test = [], []
    for lid, v in sorted(by_lec.items()):
        dev += v[: take[lid]]
        test += v[take[lid]:]
    return sorted(dev, key=lambda r: r["query_id"]), sorted(test, key=lambda r: r["query_id"])


def write_split(all_path: str | Path, out_dir: str | Path, n_dev: int = 20, seed: int = 2026, force: bool = False) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    dev_p, test_p = out_dir / "queries_dev.jsonl", out_dir / "queries_test.jsonl"
    if test_p.exists() and not force:
        raise FileExistsError(
            f"{test_p} exists. Re-splitting after looking at results leaks the test set; "
            "pass --force only if no system has been evaluated on it yet."
        )
    dev, test = split_queries(read_jsonl(all_path), n_dev, seed)
    write_jsonl(dev_p, dev)
    write_jsonl(test_p, test)
    return dev_p, test_p


def load_queries(path: str | Path) -> list[Query]:
    return [Query.from_dict(r) for r in read_jsonl(path)]


# --------------------------------------------------------------------------------------------
# peer annotation
# --------------------------------------------------------------------------------------------
def make_peer_sheet(rows: list[dict], lectures: list[Lecture], out_csv: str | Path, n: int = 15, seed: int = 7) -> list[dict]:
    """Sample ``n`` queries spread across lectures; the sheet HIDES the original answer."""
    rng = random.Random(seed)
    url = {lec.lecture_id: lec.video_url for lec in lectures}
    by_lec: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_lec[r["lecture_id"]].append(r)
    pools = [rng.sample(v, len(v)) for _, v in sorted(by_lec.items())]
    picked: list[dict] = []
    while len(picked) < min(n, len(rows)):
        for p in pools:
            if p and len(picked) < n:
                picked.append(p.pop())
    sheet = [
        {"query_id": r["query_id"], "lecture_id": r["lecture_id"], "video_url": url.get(r["lecture_id"], ""),
         "query": r["query"], "answer_start": "", "answer_end": "", "annotator": "", "notes": ""}
        for r in sorted(picked, key=lambda r: r["query_id"])
    ]
    write_csv(out_csv, sheet)
    return sheet


def peer_agreement(all_rows: list[dict], peer_csv: str | Path, transcripts: dict[str, Transcript] | None = None, **kw) -> dict:
    orig = {r["query_id"]: r for r in all_rows}
    pairs = []
    for r in read_csv(peer_csv):
        if not str(r.get("answer_start", "")).strip():
            continue
        o = orig.get(r["query_id"])
        if o is None:
            raise ValueError(f"peer sheet has unknown query_id {r['query_id']!r}")
        pairs.append({
            "query_id": r["query_id"], "lecture_id": o["lecture_id"],
            "a_start": float(o["answer_start"]), "a_end": float(o["answer_end"]),
            "b_start": parse_time(r["answer_start"]), "b_end": parse_time(r["answer_end"]),
        })
    if not pairs:
        raise ValueError(f"no filled-in rows in {peer_csv}")
    durations = {lid: duration_of(t) for lid, t in (transcripts or {}).items()}
    return agreement_report(pairs, durations, **kw)
