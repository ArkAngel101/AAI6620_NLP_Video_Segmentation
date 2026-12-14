"""ASR-noise experiment: how much do recognition errors hurt segmentation and retrieval?

Design (CPU-only by default)
----------------------------
YTSeg already contains, for every video, the reference caption transcript (``ref``) and
Whisper-tiny (``wt``) / Whisper-large (``wl``) transcripts, each with boundary labels that the
dataset authors projected from the chapter timestamps. So for each test video we can measure

  1. WER(asr vs ref)                                       -- per video and corpus-level
  2. segmentation quality on ref vs on asr (same segmenter). The ASR variant splits the text
     into different sentences, so its hypothesis boundaries are first mapped onto the
     *reference* sentence grid by word alignment and both variants are scored against the same
     reference labels with the same n and Pk/WD window k (``grid="ref"``, the reported delta).
     Scoring each variant on its own sentences and own labels (``grid="own"``, kept for
     comparison) mixes sentence-splitting differences into the delta: a change in the number
     of sentences alone changes n, k and the gold labels.
  3. retrieval quality on ref vs on asr with a *title-as-query* proxy: the creator chapter
     title is the query, the chapter's sentence span is the answer, and a hit uses the same
     +/- tolerance rule as the OCW evaluation (in sentence units here)

and report Delta = asr - ref with paired bootstrap CIs over videos, plus the per-video
correlation between WER and Delta WindowDiff (Spearman). Optionally, ``retranscribe_ytseg`` adds
a Whisper-base (or any size) variant from YTSeg's audio, projecting the chapter timestamps onto
the new sentences, which is what the proposal's 5-8 GPU-hour plan would have produced.

Speaker / accent breakdowns: YTSeg provides ``speaker_category`` (single / single_weak /
multiple) and ``num_speakers`` but NO accent metadata. Accent analysis is therefore only possible
on the OCW lectures (``speaker_accent`` in lectures.yaml, filled only from public
self-description), with n = 8 speakers -> descriptive, not inferential.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from lecture_navigator.asr.wer import WERResult, corpus_wer, wer
from lecture_navigator.data.ytseg import YTSegVideo
from lecture_navigator.evaluation.retrieval import is_hit
from lecture_navigator.evaluation.segmentation import labels_to_starts, prf, score_document
from lecture_navigator.evaluation.stats import bootstrap_ci, paired_bootstrap
from lecture_navigator.retrieval.base import Retriever
from lecture_navigator.schemas import Segment
from lecture_navigator.segmentation.baselines.base import Segmenter
from lecture_navigator.utils.text import content_words

log = logging.getLogger(__name__)
GENERIC_TITLE = re.compile(
    r"^(intro(duction)?|outro|conclusion|summary|recap|q\s*&?\s*a|questions?|sponsor(ed)?|"
    r"ending|end|credits|start|beginning|overview|wrap[- ]?up|final thoughts)\b",
    re.IGNORECASE,
)


def match_videos(ref: Sequence[YTSegVideo], asr: Sequence[YTSegVideo]) -> list[tuple[YTSegVideo, YTSegVideo]]:
    by_id = {v.video_id: v for v in asr}
    pairs = [(r, by_id[r.video_id]) for r in ref if r.video_id in by_id]
    if len(pairs) < len(ref):
        log.warning("%d/%d reference videos have no ASR counterpart", len(ref) - len(pairs), len(ref))
    return pairs


def wer_table(pairs: Sequence[tuple[YTSegVideo, YTSegVideo]]) -> list[dict]:
    rows = []
    for r, a in pairs:
        w: WERResult = wer(" ".join(r.sentences), " ".join(a.sentences))
        rows.append({
            "video_id": r.video_id, "channel_id": r.channel_id, "speaker_category": r.speaker_category or "unknown",
            "num_speakers": r.num_speakers, "duration": r.duration, **w.to_dict(),
        })
    return rows


def _word_offsets(sentences: Sequence[str]) -> list[int]:
    """Index of the first word of each sentence in the concatenated word stream."""
    offs, total = [], 0
    for s in sentences:
        offs.append(total)
        total += len(s.split())
    return offs


def map_starts_to_ref(ref: YTSegVideo, asr: YTSegVideo, asr_starts: Sequence[int]) -> list[int]:
    """Map segment starts on the ASR sentences onto the reference sentence grid.

    ASR words are aligned to reference words (``difflib`` matching blocks on normalised words,
    linear interpolation between matched anchors); each ASR start then becomes the reference
    sentence whose first word is nearest the aligned position.
    """
    import bisect
    from difflib import SequenceMatcher

    rw = [w.lower().strip(".,!?;:\"'()") for s in ref.sentences for w in s.split()]
    aw = [w.lower().strip(".,!?;:\"'()") for s in asr.sentences for w in s.split()]
    a_off, r_off = _word_offsets(asr.sentences), _word_offsets(ref.sentences)
    if not rw or not aw:
        return [0]
    xs, ys = [0.0], [0.0]
    for blk in SequenceMatcher(None, aw, rw, autojunk=len(aw) > 2000).get_matching_blocks():
        if blk.size:
            xs += [blk.a, blk.a + blk.size - 1]
            ys += [blk.b, blk.b + blk.size - 1]
    xs.append(float(len(aw)))
    ys.append(float(len(rw)))
    order = np.argsort(xs, kind="stable")
    xs_a, ys_a = np.asarray(xs)[order], np.maximum.accumulate(np.asarray(ys)[order])
    out = {0}
    for s in asr_starts:
        if s <= 0 or s >= len(a_off):
            continue
        pos = float(np.interp(a_off[s], xs_a, ys_a))
        j = bisect.bisect_left(r_off, pos)
        cands = [c for c in (j - 1, j) if 0 < c < len(r_off)]
        if cands:
            out.add(min(cands, key=lambda c: abs(r_off[c] - pos)))
    return sorted(out)


def _sent_segments(video_id: str, n: int, starts: list[int]) -> list[Segment]:
    """Segments in *sentence time* (start = sentence index) for the title-as-query proxy."""
    ends = starts[1:] + [n]
    return [
        Segment(segment_id=f"{video_id}:{k}", lecture_id=video_id, start=float(s), end=float(e - 1), sent_start=s, sent_end=e, text="")
        for k, (s, e) in enumerate(zip(starts, ends))
    ]


def title_queries(v: YTSegVideo, min_content_words: int = 2) -> list[tuple[str, int, int]]:
    """(title, span_start, span_end) for informative chapter titles."""
    spans = v.segment_spans()
    if len(spans) != len(v.chapter_titles):
        return []
    out = []
    for t, (s, e) in zip(v.chapter_titles, spans):
        t = t.strip()
        if GENERIC_TITLE.match(t) or len(content_words(t)) < min_content_words:
            continue
        out.append((t, s, e))
    return out


def title_retrieval(
    v: YTSegVideo,
    starts: list[int],
    retriever_factory: Callable[[], Retriever],
    tol_sentences: int = 2,
    top_k: int = 5,
) -> list[dict]:
    """Hit@1 / RR for each informative chapter title of ``v`` against segments ``starts``."""
    segs = _sent_segments(v.video_id, len(v.sentences), starts)
    for s in segs:
        s.text = " ".join(v.sentences[s.sent_start : s.sent_end])
    retriever = retriever_factory()
    retriever.index(segs)
    rows = []
    for k, (title, cs, ce) in enumerate(title_queries(v)):
        res = retriever.search(title, top_k=top_k)
        first = next((x.rank for x in res if is_hit(x.segment.start, cs, ce - 1, tol_sentences)), None)
        rows.append({"video_id": v.video_id, "qid": f"{v.video_id}#{k}", "hit@1": float(first == 1), "rr": 1.0 / first if first else 0.0})
    return rows


def run_degradation(
    pairs: Sequence[tuple[YTSegVideo, YTSegVideo]],
    segmenters: dict[str, Segmenter],
    retriever_factory: Callable[[], Retriever] | None = None,
    include_gold_retrieval: bool = True,
    n_boot: int = 5000,
    seed: int = 0,
) -> dict:
    """Core experiment. Returns a JSON-serialisable dict of tables.

    Retrieval is run once per segmenter (compound effect: noisy text AND noisy boundaries) and,
    with ``include_gold_retrieval``, once on each variant's gold chapters (``"gold"`` row: the
    effect of noisy text alone). The gap between the two rows separates the two error sources.
    """
    wt = wer_table(pairs)
    wer_by_vid = {row["video_id"]: row["wer"] for row in wt}
    out: dict = {
        "videos": len(pairs),
        "corpus_wer": corpus_wer([_as_wer(row) for row in wt]),
        "per_video_wer": bootstrap_ci([row["wer"] for row in wt], n_boot=n_boot, seed=seed).to_dict(),
        "segmentation": {},
        "retrieval": {},
        "by_speaker_category": {},
    }

    groups: dict[str, list[float]] = defaultdict(list)
    for row in wt:
        groups[row["speaker_category"]].append(row["wer"])
    out["by_speaker_category"] = {g: bootstrap_ci(v, n_boot=n_boot, seed=seed).to_dict() for g, v in sorted(groups.items())}

    def _doc(vid: str, gold: list[int], hyp: list[int], n: int) -> dict:
        d = score_document(vid, gold, hyp, n)
        return {"video_id": vid, "windowdiff": d.windowdiff, "pk": d.pk, "f1_tol": prf(d.tp_tol, d.fp_tol, d.fn_tol)[2]}

    for name, seg in segmenters.items():
        # "ref"/"asr": both scored on the REFERENCE sentence grid against the reference labels
        # (asr hypotheses mapped by word alignment). "asr_own_grid": the asr variant scored on
        # its own sentences and labels -- reported for comparison only.
        per: dict[str, list[dict]] = {"ref": [], "asr": [], "asr_own_grid": []}
        hyps: dict[tuple[str, str], list[int]] = {}
        for ref_video, asr_video in pairs:
            ref_gold = labels_to_starts(ref_video.labels)
            n_ref = len(ref_video.sentences)
            hyp_ref = seg.segment(ref_video.sentences)
            hyp_asr = seg.segment(asr_video.sentences)
            hyps[("ref", ref_video.video_id)] = hyp_ref
            hyps[("asr", asr_video.video_id)] = hyp_asr
            per["ref"].append(_doc(ref_video.video_id, ref_gold, hyp_ref, n_ref))
            per["asr"].append(_doc(asr_video.video_id, ref_gold, map_starts_to_ref(ref_video, asr_video, hyp_asr), n_ref))
            per["asr_own_grid"].append(
                _doc(asr_video.video_id, labels_to_starts(asr_video.labels), hyp_asr, len(asr_video.sentences))
            )
        res: dict = {"grid": "ref"}
        for metric in ("windowdiff", "pk", "f1_tol"):
            a_ = [x[metric] for x in per["asr"]]
            r_ = [x[metric] for x in per["ref"]]
            o_ = [x[metric] for x in per["asr_own_grid"]]
            res[metric] = {
                "ref": bootstrap_ci(r_, n_boot=n_boot, seed=seed).to_dict(),
                "asr": bootstrap_ci(a_, n_boot=n_boot, seed=seed).to_dict(),
                "delta_asr_minus_ref": paired_bootstrap(a_, r_, n_boot=n_boot, seed=seed).to_dict(),
                "asr_own_grid": bootstrap_ci(o_, n_boot=n_boot, seed=seed).to_dict(),
            }
        dwd = [x["windowdiff"] - y["windowdiff"] for x, y in zip(per["asr"], per["ref"])]
        res["spearman_wer_vs_delta_wd"] = _spearman([wer_by_vid[x["video_id"]] for x in per["asr"]], dwd)
        out["segmentation"][name] = res

        if retriever_factory is not None:
            out["retrieval"][name] = _retrieval_delta(pairs, lambda tag, v, hyps=hyps: hyps[(tag, v.video_id)], retriever_factory, n_boot, seed)

    if retriever_factory is not None and include_gold_retrieval:
        out["retrieval"]["gold"] = _retrieval_delta(pairs, lambda tag, v: labels_to_starts(v.labels), retriever_factory, n_boot, seed)
    out["per_video"] = wt
    return out


def _retrieval_delta(pairs, starts_of, retriever_factory, n_boot: int, seed: int) -> dict:
    rr: dict[str, list[dict]] = {"ref": [], "asr": []}
    for ref_video, asr_video in pairs:
        for tag, v in (("ref", ref_video), ("asr", asr_video)):
            rr[tag] += title_retrieval(v, starts_of(tag, v), retriever_factory)
    idx = {tag: {x["qid"]: x for x in rows} for tag, rows in rr.items()}
    common = sorted(set(idx["ref"]) & set(idx["asr"]))
    dropped = len(set(idx["ref"]) ^ set(idx["asr"]))
    if dropped:
        log.warning("title-as-query proxy: %d queries exist in only one variant and are excluded "
                    "(chapter count differs between variants)", dropped)
    res: dict = {"queries": len(common), "queries_excluded": dropped}
    for metric in ("hit@1", "rr"):
        a_ = [idx["asr"][q][metric] for q in common]
        r_ = [idx["ref"][q][metric] for q in common]
        res[metric] = {
            "ref": bootstrap_ci(r_, n_boot=n_boot, seed=seed).to_dict(),
            "asr": bootstrap_ci(a_, n_boot=n_boot, seed=seed).to_dict(),
            "delta_asr_minus_ref": paired_bootstrap(a_, r_, n_boot=n_boot, seed=seed).to_dict(),
        }
    return res


def _as_wer(row: dict) -> WERResult:
    return WERResult(**{k: row[k] for k in ("wer", "ref_words", "hyp_words", "errors")})


def _spearman(x: Sequence[float], y: Sequence[float]) -> dict:
    xs, ys = np.asarray(x, float), np.asarray(y, float)
    if xs.size < 3 or np.all(xs == xs[0]) or np.all(ys == ys[0]):
        return {"rho": float("nan"), "p": float("nan"), "n": int(xs.size)}
    from scipy.stats import spearmanr

    rho, p = spearmanr(xs, ys)
    return {"rho": float(rho), "p": float(p), "n": int(xs.size)}


# --------------------------------------------------------------------------------------------
# optional: re-transcribe YTSeg audio with another Whisper size
# --------------------------------------------------------------------------------------------
def project_chapters(sentence_starts: Sequence[float], chapter_timestamps: Sequence[float]) -> list[int]:
    """Start labels for new ASR sentences from chapter start times (nearest sentence start),
    as in Retkowski et al.'s timestamp projection.

    Every chapter keeps its own start sentence: a chapter whose nearest sentence is already
    taken by the previous chapter (or is sentence 0) moves to the next free sentence, so two
    close timestamps never merge and chapter count == title count. A chapter is dropped (with a
    warning) only when the transcript runs out of sentences."""
    n = len(sentence_starts)
    labels = [0] * n
    if n == 0:
        return labels
    labels[0] = 1
    st = np.asarray(sentence_starts, dtype=float)
    prev = 0
    stamps = sorted(float(t) for t in chapter_timestamps)
    for k, ts in enumerate(stamps[1:], start=1):
        j = max(int(np.argmin(np.abs(st - ts))), prev + 1)
        if j >= n:
            log.warning("project_chapters: %d of %d chapters dropped (no sentences left)", len(stamps) - k, len(stamps))
            break
        labels[j] = 1
        prev = j
    return labels


def retranscribe_ytseg(
    ref_videos: Sequence[YTSegVideo],
    out_path: str | Path,
    whisper_model: str = "base",
    n: int = 100,
    seed: int = 0,
    work_dir: str | Path = "data/cache/ytseg_audio",
    cache_dir: str | Path = "data/cache/asr",
) -> int:
    """Stream YTSeg test audio from the Hub, transcribe ``n`` videos (same subset for every
    model size, chosen by ``seed``), write ``ytseg_test_w{model}.jsonl``. Needs ``[asr]`` extras
    and Hub access; ~3-5 min per hour of audio for ``base`` on a T4."""
    import random

    from datasets import Audio, load_dataset

    from lecture_navigator.asr.whisper import WhisperConfig, WhisperTranscriber
    from lecture_navigator.utils.io import write_jsonl

    want = {v.video_id for v in random.Random(seed).sample(list(ref_videos), min(n, len(ref_videos)))}
    by_id = {v.video_id: v for v in ref_videos}
    ds = load_dataset("retkowski/ytseg", "audio", split="test", streaming=True).cast_column("audio", Audio(decode=False))
    tr = WhisperTranscriber(WhisperConfig(model=whisper_model), cache_dir=cache_dir)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, raw in enumerate(ds):
        if i == 0:
            # the "audio" config's schema is inferred from the dataset card; fail clearly if wrong
            missing = [k for k in ("video_id", "audio") if k not in raw]
            if missing:
                raise KeyError(f"retkowski/ytseg 'audio' config lacks {missing}; available fields: {sorted(raw)}")
        vid = str(raw["video_id"])
        if vid not in want:
            continue
        audio = raw["audio"]
        p = work / f"{vid}.mp3"
        if not p.exists():
            if audio.get("bytes"):
                p.write_bytes(audio["bytes"])
            elif audio.get("path") and Path(audio["path"]).is_file():
                p = Path(audio["path"])
            else:
                # streamed rows usually carry bytes; a bare remote/relative path is not readable here
                raise FileNotFoundError(f"{vid}: audio has no bytes and path {audio.get('path')!r} is not a local file")
        t, _ = tr.transcribe(p, vid)
        ref = by_id[vid]
        stamps = ref.chapter_timestamps or [float(x) for x in raw.get("chapter_timestamps") or []]
        if not stamps:
            log.warning("%s: no chapter timestamps; skipped", vid)
            continue
        labels = project_chapters([s.start for s in t.sentences], stamps)
        v = YTSegVideo(
            video_id=vid, sentences=[s.text for s in t.sentences], labels=labels, variant=f"w{whisper_model}",
            channel_id=ref.channel_id, chapter_titles=ref.chapter_titles, chapter_timestamps=stamps,
            duration=ref.duration, speaker_category=ref.speaker_category, num_speakers=ref.num_speakers,
            label_source="projected:timestamps",
        )
        rows.append(v.to_json())
        log.info("[%d/%d] %s: %d sentences", len(rows), len(want), vid, len(v.sentences))
        if len(rows) == len(want):
            break
    return write_jsonl(out_path, rows)


def ocw_wer(lectures, transcripts: dict) -> dict:
    """Per-lecture WER against OCW's own transcripts (``reference_transcript`` in the manifest),
    grouped by the optional ``speaker_accent`` field. Descriptive only (n = number of lectures)."""
    rows = []
    for lec in lectures:
        if not lec.reference_transcript or lec.lecture_id not in transcripts:
            continue
        ref_text = read_reference_transcript(lec.reference_transcript)
        hyp = " ".join(s.text for s in transcripts[lec.lecture_id].sentences)
        w = wer(ref_text, hyp)
        rows.append({"lecture_id": lec.lecture_id, "lecturer": lec.lecturer, "speaker_accent": lec.speaker_accent or "unknown", **w.to_dict()})
    groups: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        groups[r["speaker_accent"]].append(r["wer"])
    return {
        "lectures": rows,
        "corpus_wer": corpus_wer([_as_wer(r) for r in rows]) if rows else float("nan"),
        "by_accent": {g: {"n_lectures": len(v), "mean_wer": float(np.mean(v)), "min": float(min(v)), "max": float(max(v))} for g, v in groups.items()},
        "note": "n = lectures per group; descriptive only, no significance claims",
    }


_SRT_TS = re.compile(r"^\d+$|-->|^WEBVTT")
_SPEAKER = re.compile(r"^[A-Z][A-Z .'-]{1,40}:\s*")  # "PROFESSOR:", "ERIC GRIMSON:"
_NAME_LINE = re.compile(r"^[A-Z]{3,}( [A-Z]\.?)?$")  # first half of a wrapped speaker label


def read_reference_transcript(path: str | Path) -> str:
    """Plain text from .txt / .srt / .vtt (cue numbers, timings and tags removed) or an OCW
    transcript .pdf (needs ``pip install pypdf``): speaker labels and [notes] removed, the word in an
    uncertain "[? word ?]" kept."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        lines = [ln.strip() for pg in PdfReader(path).pages for ln in (pg.extract_text() or "").splitlines()]
        # drop the "MITOCW | title" header, page numbers and wrapped first names ("STEVEN G." / "JOHNSON:")
        lines = [ln for ln in lines if ln and not ln.startswith("MITOCW |") and not ln.isdigit() and not _NAME_LINE.match(ln)]
        text = " ".join(_SPEAKER.sub("", ln) for ln in lines)
        text = re.sub(r"\[[^\]]*\]", " ", re.sub(r"\[\?\s*([^\]]*?)\s*\?\]", r"\1", text))
        return " ".join(text.split())
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    keep = [re.sub(r"<[^>]+>", "", ln).strip() for ln in lines if ln.strip() and not _SRT_TS.search(ln.strip())]
    return " ".join(keep)
