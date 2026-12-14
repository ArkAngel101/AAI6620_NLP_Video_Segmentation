"""YTSeg preprocessing (Retkowski & Waibel, 2024).

Produces the files Bijay's training code consumes (docs/interfaces.md):

    data/processed/ytseg_{split}.jsonl          {"video_id", "sentences", "labels", ...}
    data/processed/ytseg_titles_{split}.jsonl   {"text", "title", ...}

plus ASR-variant files for the ASR-noise experiment (``ytseg_test_wt.jsonl`` etc.).

Label convention (ours, fixed by the interface): ``labels[i] == 1`` iff sentence *i* is the
FIRST sentence of a chapter, and ``labels[0] == 1``.

YTSeg ships binary targets whose convention is not stated on the dataset card. We therefore
derive labels from the ``[CSTART] title [CEND]`` markers in ``target_text_ref`` whenever they
are present (unambiguous), and otherwise auto-detect start- vs end-of-segment convention on a
sample of videos (or take ``--label-convention`` explicitly). The decision and the agreement
rate are written to ``manifest.json`` so the choice is auditable.

Two upstream schemas are supported:
  * current HF configs (``text`` config): ``text_ref|text_wt|text_wl``,
    ``target_binary_ref|..._wt|..._wl``, ``target_text_ref``, ``chapter_titles``,
    ``chapter_timestamps``, ``channel_id``, ``video_id``, ``speaker_category``, ``duration`` ...
  * the original release (``yt_seg.{split}.json``): ``text``, ``targets``, ...
"""

from __future__ import annotations

import bisect
import json
import logging
import random
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

log = logging.getLogger(__name__)

Convention = Literal["start", "end"]
CONVENTIONS: tuple[Convention, Convention] = ("start", "end")
VARIANTS: dict[str, tuple[str, str]] = {
    # variant -> (sentence field, binary-target field)
    "ref": ("text_ref", "target_binary_ref"),  # reference (caption) transcript
    "wt": ("text_wt", "target_binary_wt"),  # Whisper-tiny ASR transcript
    "wl": ("text_wl", "target_binary_wl"),  # Whisper-large ASR transcript
}
SPLIT_ALIASES = {"train": "train", "val": "validation", "validation": "validation", "test": "test"}
HF_DATASET = "retkowski/ytseg"
_MARKER_RE = re.compile(r"\[CSTART\](.*?)\[CEND\]", re.DOTALL)
_WS_RE = re.compile(r"\s+")


@dataclass
class YTSegVideo:
    video_id: str
    sentences: list[str]
    labels: list[int]  # start convention, labels[0] == 1
    variant: str = "ref"
    channel_id: str | None = None
    chapter_titles: list[str] = field(default_factory=list)
    chapter_timestamps: list[float] = field(default_factory=list)
    duration: float | None = None
    speaker_category: str | None = None
    num_speakers: int | None = None
    dominant_speaker_proportion: float | None = None
    label_source: str = ""  # "markers" | "binary:start" | "binary:end"

    @property
    def n_segments(self) -> int:
        return int(sum(self.labels))

    def segment_spans(self) -> list[tuple[int, int]]:
        starts = [i for i, y in enumerate(self.labels) if y]
        ends = starts[1:] + [len(self.sentences)]
        return list(zip(starts, ends))

    def to_json(self) -> dict:
        d = asdict(self)
        return {k: v for k, v in d.items() if v not in (None, [], "")}


# --------------------------------------------------------------------------------------------
# label helpers
# --------------------------------------------------------------------------------------------
def parse_binary(target) -> list[int]:
    """'|=000100' / '000100' / [0,0,0,1,...] -> list[int]."""
    if target is None:
        return []
    if isinstance(target, str):
        s = target.strip().lstrip("|=").strip()
        bad = set(s) - {"0", "1"}
        if bad:
            raise ValueError(f"unexpected characters in binary target: {sorted(bad)[:5]}")
        return [int(c) for c in s]
    return [int(x) for x in target]


def binary_to_start_labels(binary: list[int], convention: Convention) -> list[int]:
    """Convert upstream binary targets to our start-of-segment labels (labels[0] == 1)."""
    n = len(binary)
    if n == 0:
        return []
    if convention == "start":
        labels = list(binary)
    elif convention == "end":
        # binary[i] == 1 marks the LAST sentence of a segment -> sentence i+1 starts one
        labels = [0] * n
        for i in range(n - 1):
            if binary[i]:
                labels[i + 1] = 1
    else:
        raise ValueError(f"unknown convention {convention!r}")
    labels[0] = 1
    return labels


def _squash(s: str) -> str:
    return _WS_RE.sub("", s)


def labels_from_markers(sentences: list[str], target_text: str) -> list[int] | None:
    """Derive start labels from a transcript annotated with ``[CSTART] title [CEND]`` markers.

    Alignment is done on whitespace-free character offsets, so it is robust to how the marked
    text joins sentences. Returns None unless the marked text equals ``sentences`` exactly
    (ignoring whitespace) -- a partial match would shift every later boundary.
    """
    if not target_text or "[CSTART]" not in target_text:
        return None
    chunks = _MARKER_RE.split(target_text)
    # split() with one group -> [pre, title1, body1, title2, body2, ...]
    bodies = [_squash(chunks[i]) for i in range(2, len(chunks), 2)]
    if _squash(chunks[0]):
        bodies = [_squash(chunks[0])] + bodies  # text before the first marker
    if not bodies:
        return None
    # character offset at which each sentence starts (whitespace removed)
    starts_off, total = [], 0
    for s in sentences:
        starts_off.append(total)
        total += len(_squash(s))
    body_total = sum(len(b) for b in bodies)
    if body_total == 0 or body_total != total:
        # Boundaries are placed by cumulative character offset, so ANY length difference would
        # shift every later boundary. Require the marked text to equal the sentences exactly
        # (whitespace aside); otherwise fall back to the binary targets.
        return None
    labels = [0] * len(sentences)
    labels[0] = 1
    boundary_char = 0
    for b in bodies[:-1]:
        boundary_char += len(b)
        # first sentence of the next chapter = sentence whose start offset is nearest
        j = bisect.bisect_left(starts_off, boundary_char)
        cands = [c for c in (j - 1, j) if 0 < c < len(sentences)]
        if not cands:
            continue
        best = min(cands, key=lambda c: abs(starts_off[c] - boundary_char))
        labels[best] = 1
    return labels


def detect_convention(binaries: Iterable[list[int]], n_chapters: Iterable[int | None]) -> Convention:
    """Heuristic convention detection when no markers are available.

    * end-convention files usually mark the last sentence (binary[-1] == 1) or have
      n_chapters - 1 ones with binary[0] == 0;
    * start-convention files usually have binary[0] == 1.
    """
    first_on = last_on = n = 0
    for b, _ in zip(binaries, n_chapters):
        if not b:
            continue
        n += 1
        first_on += b[0] == 1
        last_on += b[-1] == 1
    if n == 0:
        raise ValueError("no targets to detect the label convention from")
    if first_on / n > 0.8 and last_on / n < 0.2:
        return "start"
    if last_on / n > 0.8 and first_on / n < 0.2:
        return "end"
    raise ValueError(
        f"cannot auto-detect the label convention (first=1 in {first_on}/{n}, last=1 in "
        f"{last_on}/{n}); pass --label-convention start|end explicitly after inspecting a video"
    )


# --------------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------------
def _as_sentences(x) -> list[str]:
    if x is None:
        return []
    if isinstance(x, str):
        return [s for s in x.split("\n") if s.strip()]
    return [str(s) for s in x]


def _num(x, cast=float):
    try:
        return cast(x) if x is not None and x != "" else None
    except (TypeError, ValueError):
        return None


def iter_raw_records(source: str | Path, split: str, streaming: bool = False) -> Iterator[dict]:
    """Yield raw YTSeg records.

    ``source`` is either ``"hf"`` (Hugging Face Hub, ``text`` config), a directory containing
    ``yt_seg.{split}.json`` / ``{split}*.parquet`` / ``{split}*.jsonl``, or a single file.
    """
    split_hf = SPLIT_ALIASES.get(split, split)
    if str(source) == "hf":
        from datasets import load_dataset  # heavy import only when needed

        ds = load_dataset(HF_DATASET, "text", split=split_hf, streaming=streaming)
        yield from ds
        return

    p = Path(source)
    if p.is_dir():
        short = "val" if split_hf == "validation" else split_hf
        candidates = (
            sorted(p.glob(f"yt_seg.{short}.json"))
            + sorted(p.glob(f"yt_seg.{split_hf}.json"))
            + _one_parquet_config(sorted(p.glob(f"**/{split_hf}-*.parquet")))
            + sorted(p.glob(f"**/{split_hf}*.jsonl"))
            + sorted(p.glob(f"**/{short}*.jsonl"))
        )
        if not candidates:
            raise FileNotFoundError(f"no YTSeg files for split {split!r} under {p}")
        files = list(dict.fromkeys(candidates))
    else:
        files = [p]
    for f in files:
        yield from _iter_file(f)


def _one_parquet_config(files: list[Path]) -> list[Path]:
    """A Hub snapshot holds one folder per dataset config (e.g. ``text/``, ``audio/``), each with
    its own ``{split}-*.parquet`` shards. Read exactly one config -- ``text`` if present --
    so a split is never read twice."""
    groups: dict[Path, list[Path]] = {}
    for f in files:
        groups.setdefault(f.parent, []).append(f)
    if len(groups) <= 1:
        return files
    text = [d for d in groups if "text" in d.parts]
    if len(text) == 1:
        return groups[text[0]]
    raise ValueError(f"split shards found in several config folders {sorted(map(str, groups))}; point --source at one")


def _iter_file(f: Path) -> Iterator[dict]:
    if f.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(f).iter_batches(batch_size=256):
            yield from batch.to_pylist()
        return
    with open(f, encoding="utf-8") as fh:
        head = fh.read(1)
        while head and head.isspace():
            head = fh.read(1)
        fh.seek(0)
        if head == "[":
            yield from json.load(fh)
        else:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def normalize_record(
    raw: dict, variant: str = "ref", convention: Convention | None = None
) -> YTSegVideo | None:
    """Raw upstream record -> YTSegVideo in our label convention. None if unusable."""
    sent_field, bin_field = VARIANTS[variant]
    if sent_field not in raw and variant == "ref" and "text" in raw:
        sent_field, bin_field = "text", "targets"  # original release schema
    sentences = [s.strip() for s in _as_sentences(raw.get(sent_field))]
    keep = [i for i, s in enumerate(sentences) if s]
    if not keep:
        return None
    binary = parse_binary(raw.get(bin_field))

    labels, source = None, ""
    if variant == "ref" and raw.get("target_text_ref"):
        labels = labels_from_markers([sentences[i] for i in keep], raw["target_text_ref"])
        source = "markers" if labels is not None else ""
    if labels is None:
        if len(binary) != len(sentences):
            log.debug("skip %s: %d sentences vs %d targets", raw.get("video_id"), len(sentences), len(binary))
            return None
        if convention is None:
            raise ValueError(
                f"video {raw.get('video_id')}: markers do not align and the binary-target convention "
                "could not be determined; rerun with --label-convention start|end"
            )
        full = binary_to_start_labels(binary, convention)
        # drop empty sentences, moving any boundary on a dropped sentence to the next kept one
        keep_set = set(keep)
        labels, carry = [], 0
        for i, y in enumerate(full):
            if i in keep_set:
                labels.append(1 if (y or carry) else 0)
                carry = 0
            else:
                carry = carry or y
        source = f"binary:{convention}"
    sentences = [sentences[i] for i in keep]
    labels[0] = 1

    titles = [str(t) for t in (raw.get("chapter_titles") or [])]
    stamps = [float(t) for t in (raw.get("chapter_timestamps") or []) if _num(t) is not None]
    return YTSegVideo(
        video_id=str(raw.get("video_id") or raw.get("id")),
        sentences=sentences,
        labels=labels,
        variant=variant,
        channel_id=raw.get("channel_id"),
        chapter_titles=titles,
        chapter_timestamps=stamps,
        duration=_num(raw.get("duration")),
        speaker_category=raw.get("speaker_category"),
        num_speakers=_num(raw.get("num_speakers"), int),
        dominant_speaker_proportion=_num(raw.get("dominant_speaker_proportion")),
        label_source=source,
    )


def resolve_convention(
    raws: list[dict], variant: str = "ref", requested: str = "auto"
) -> tuple[Convention | None, dict]:
    """Decide the binary-target convention, cross-checking against marker-derived labels.
    Returns None when it cannot be determined (see the report's ``note``)."""
    sent_field, bin_field = VARIANTS[variant]
    report: dict = {"requested": requested, "variant": variant}
    agree = {"start": 0, "end": 0}
    checked = 0
    for raw in raws:
        sf, bf = (sent_field, bin_field) if sent_field in raw else ("text", "targets")
        sents = _as_sentences(raw.get(sf))
        binary = parse_binary(raw.get(bf))
        if variant != "ref" or not raw.get("target_text_ref") or len(binary) != len(sents):
            continue
        if any(not s.strip() for s in sents):
            continue
        gold = labels_from_markers([s.strip() for s in sents], raw["target_text_ref"])
        if gold is None:
            continue
        checked += 1
        for candidate in CONVENTIONS:
            agree[candidate] += binary_to_start_labels(binary, candidate) == gold
    report["marker_checked_videos"] = checked
    report["agreement"] = {k: (v / checked if checked else None) for k, v in agree.items()}

    conv: Convention | None
    if requested == "start":
        conv = "start"
    elif requested == "end":
        conv = "end"
    elif checked:
        conv = "start" if agree["start"] >= agree["end"] else "end"
    else:
        try:
            conv = detect_convention(
                (parse_binary(r.get(bin_field, r.get("targets"))) for r in raws),
                (len(r.get("chapter_titles") or []) or None for r in raws),
            )
        except ValueError:
            # Not fatal yet: videos whose markers align never need the convention. Any video
            # that must fall back to the binary targets will raise in ``normalize_record``.
            conv = None
            report["note"] = ("convention undetermined: only marker-aligned videos can be labelled; "
                              "pass --label-convention start|end to label the rest")
    report["chosen"] = conv
    if conv is not None and checked and report["agreement"][conv] is not None and report["agreement"][conv] < 0.9:
        log.warning(
            "binary targets agree with marker labels on only %.0f%% of videos under the %r "
            "convention; marker-derived labels will be used where available",
            100 * report["agreement"][conv],
            conv,
        )
    return conv, report


# --------------------------------------------------------------------------------------------
# derived outputs
# --------------------------------------------------------------------------------------------
def title_pairs(video: YTSegVideo, max_chars: int | None = None) -> list[dict]:
    """(segment text, creator title) pairs; skipped when chapter count != title count."""
    spans = video.segment_spans()
    if not video.chapter_titles or len(video.chapter_titles) != len(spans):
        return []
    out = []
    for k, ((s, e), title) in enumerate(zip(spans, video.chapter_titles)):
        text = " ".join(video.sentences[s:e])
        if max_chars:
            text = text[:max_chars]
        title = title.strip()
        if text and title:
            out.append(
                {
                    "text": text,
                    "title": title,
                    "video_id": video.video_id,
                    "chapter_idx": k,
                    "prev_titles": video.chapter_titles[:k],
                }
            )
    return out


def window_video(video: YTSegVideo, size: int, stride: int) -> list[dict]:
    """Overlapping sentence windows (interface: keep ``video_id`` + ``offset`` for stitching).

    Use ``stride < size`` (e.g. size 128, stride 96): gap 0 of every window has no left context
    and is not a training example, so with ``stride == size`` the true boundaries that fall on
    window starts are never seen in training and are unrecoverable when stitching. Every window
    has exactly ``size`` sentences: the last one is shifted back to end at the document end
    rather than being a short tail.

    Note: Bijay's BoundaryDataset already builds local context windows per gap, so windowing is
    only needed for whole-document models (e.g. a hierarchical encoder).
    """
    if size <= 0 or stride <= 0 or stride > size:
        raise ValueError("require 0 < stride <= size")
    if stride == size:
        log.warning("window stride == size: boundaries at window starts get no training example; use stride < size")
    n = len(video.sentences)
    if n <= size:
        return [{"video_id": video.video_id, "offset": 0, "sentences": video.sentences, "labels": video.labels}]
    offsets = list(range(0, n - size, stride)) + [n - size]
    out = []
    for off in offsets:
        end = off + size
        labels = list(video.labels[off:end])
        labels[0] = 1  # interface invariant; gap 0 of a window is never a training example
        out.append(
            {
                "video_id": video.video_id,
                "offset": off,
                "sentences": video.sentences[off:end],
                "labels": labels,
                "window_true_start": int(video.labels[off]),
            }
        )
    return out


def stitch_window_probs(windows: list[tuple[int, list[float]]], n: int) -> list[float]:
    """Average per-sentence boundary probabilities predicted on overlapping windows.

    ``windows`` is a list of (offset, probs). Position 0 of a window with offset > 0 has no left
    context, so it is used only for sentences that no other window covers (as with
    ``stride == size``) rather than dropped, which would lose that boundary entirely.
    """
    acc, cnt = [0.0] * n, [0] * n
    edge_acc, edge_cnt = [0.0] * n, [0] * n
    for off, probs in windows:
        for j, p in enumerate(probs):
            i = off + j
            if i >= n:
                continue
            if j == 0 and off > 0:
                edge_acc[i] += float(p)
                edge_cnt[i] += 1
            else:
                acc[i] += float(p)
                cnt[i] += 1
    out = [
        a / c if c else (ea / ec if ec else 0.0)
        for a, c, ea, ec in zip(acc, cnt, edge_acc, edge_cnt)
    ]
    if n:
        out[0] = 1.0
    return out


# --------------------------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------------------------
@dataclass
class PrepareStats:
    split: str
    variant: str
    read: int = 0
    kept: int = 0
    skipped: int = 0
    title_pairs: int = 0
    title_mismatch: int = 0
    label_sources: Counter = field(default_factory=Counter)


def prepare_split(
    source: str | Path,
    split: str,
    out_dir: str | Path,
    variants: tuple[str, ...] = ("ref",),
    label_convention: str = "auto",
    max_videos: int | None = None,
    seed: int = 42,
    window_size: int | None = None,
    window_stride: int | None = None,
    write_titles: bool = True,
    min_sentences: int = 2,
    streaming: bool = False,
) -> dict:
    """Read one split, write ``ytseg_{split}[_{variant}].jsonl`` (+ titles). Returns a report."""
    from lecture_navigator.utils.io import write_jsonl

    split_name = "val" if SPLIT_ALIASES.get(split, split) == "validation" else split
    out_dir = Path(out_dir)
    raws = list(iter_raw_records(source, split, streaming=streaming))
    if max_videos is not None and max_videos < len(raws):
        raws = random.Random(seed).sample(raws, max_videos)
        raws.sort(key=lambda r: str(r.get("video_id")))
    report: dict = {"split": split_name, "n_raw": len(raws), "variants": {}}
    # All binary targets in one release share one encoding, so the convention is resolved once
    # on the reference transcripts (where markers allow cross-checking) and reused for ASR
    # variants, whose targets cannot be cross-checked.
    ref_conv, ref_report = resolve_convention(raws[:500], "ref", label_convention)

    for variant in variants:
        sent_field = VARIANTS[variant][0]
        if variant != "ref" and not any(sent_field in r for r in raws[:50]):
            log.warning("variant %s not present in source; skipping", variant)
            continue
        conv, conv_report = ref_conv, {**ref_report, "applied_to": variant}
        st = PrepareStats(split=split_name, variant=variant)
        videos: list[YTSegVideo] = []
        for raw in raws:
            st.read += 1
            v = normalize_record(raw, variant, conv)
            if v is None or len(v.sentences) < min_sentences:
                st.skipped += 1
                continue
            st.kept += 1
            st.label_sources[v.label_source] += 1
            videos.append(v)

        suffix = "" if variant == "ref" else f"_{variant}"
        path = out_dir / f"ytseg_{split_name}{suffix}.jsonl"
        if window_size:
            rows = (w for v in videos for w in window_video(v, window_size, window_stride or window_size))
        else:
            rows = (v.to_json() for v in videos)
        n_rows = write_jsonl(path, rows)

        if write_titles and variant == "ref":
            pairs = []
            for v in videos:
                p = title_pairs(v)
                if not p and v.chapter_titles:
                    st.title_mismatch += 1
                pairs.extend(p)
            st.title_pairs = write_jsonl(out_dir / f"ytseg_titles_{split_name}.jsonl", pairs)

        report["variants"][variant] = {
            "file": str(path),
            "rows": n_rows,
            "videos_kept": st.kept,
            "videos_skipped": st.skipped,
            "label_sources": dict(st.label_sources),
            "convention": conv_report,
            "title_pairs": st.title_pairs,
            "videos_title_count_mismatch": st.title_mismatch,
        }
        log.info("%s/%s: kept %d, skipped %d -> %s", split_name, variant, st.kept, st.skipped, path)
    return report


def load_videos(path: str | Path) -> list[YTSegVideo]:
    """Load a processed ``ytseg_*.jsonl`` file (non-windowed) back into YTSegVideo objects."""
    from lecture_navigator.utils.io import iter_jsonl

    fields = YTSegVideo.__dataclass_fields__
    out = []
    for row in iter_jsonl(path):
        if "offset" in row and row["offset"]:
            raise ValueError(f"{path} is windowed; load the non-windowed file for evaluation")
        out.append(YTSegVideo(**{k: v for k, v in row.items() if k in fields}))
    return out
