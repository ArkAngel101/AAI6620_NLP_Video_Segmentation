"""Exploratory data analysis for processed YTSeg files.

The numbers here are not decoration: three of them feed directly into the experiments.

* ``boundary_rate``            -> class imbalance; sets ``neg_pos_ratio`` / ``pos_weight``
* ``segment_len_sentences``    -> the fixed-window baseline's N (median, TRAIN split only)
* ``segments_per_video``       -> expected-count prior for TextTiling / embedding baselines
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from lecture_navigator.data.ytseg import YTSegVideo, load_videos


def _dist(xs: Sequence[float]) -> dict:
    if not xs:
        return {"n": 0}
    a = np.asarray(xs, dtype=float)
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "min": float(a.min()),
        "p10": float(np.percentile(a, 10)),
        "median": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
        "max": float(a.max()),
    }


def describe(videos: list[YTSegVideo], top_channels: int = 15) -> dict:
    n_sent = [len(v.sentences) for v in videos]
    seg_per_video = [v.n_segments for v in videos]
    seg_len = [e - s for v in videos for s, e in v.segment_spans()]
    sent_words = [len(s.split()) for v in videos for s in v.sentences]
    title_words = [len(t.split()) for v in videos for t in v.chapter_titles]
    gaps = sum(max(0, n - 1) for n in n_sent)
    boundaries = sum(max(0, k - 1) for k in seg_per_video)
    durations = [v.duration for v in videos if v.duration]
    chapter_secs = [
        b - a
        for v in videos if v.duration and len(v.chapter_timestamps) >= 1
        for a, b in zip(v.chapter_timestamps, v.chapter_timestamps[1:] + [v.duration]) if b > a
    ]
    title_mismatch = sum(1 for v in videos if v.chapter_titles and len(v.chapter_titles) != v.n_segments)
    channels = Counter(v.channel_id for v in videos if v.channel_id)
    speakers = Counter(v.speaker_category or "unknown" for v in videos)
    sources = Counter(v.label_source or "unknown" for v in videos)
    return {
        "videos": len(videos),
        "sentences_total": int(sum(n_sent)),
        "hours": float(sum(durations) / 3600) if durations else None,
        "sentences_per_video": _dist(n_sent),
        "segments_per_video": _dist(seg_per_video),
        "segment_len_sentences": _dist(seg_len),
        "sentence_len_words": _dist(sent_words),
        "title_len_words": _dist(title_words),
        "duration_sec": _dist(durations),
        "chapter_duration_sec": _dist(chapter_secs),
        "boundary_rate": boundaries / gaps if gaps else 0.0,
        "suggested_neg_pos_ratio_full": (gaps - boundaries) / boundaries if boundaries else None,
        "single_segment_videos": sum(1 for k in seg_per_video if k <= 1),
        "title_count_mismatch_videos": title_mismatch,
        "channels": len(channels),
        "top_channels": channels.most_common(top_channels),
        "speaker_category": dict(speakers),
        "label_source": dict(sources),
    }


def recommendations(train_stats: dict) -> dict:
    """Hyper-parameters derived from the TRAIN split only (never val/test)."""
    seg = train_stats["segment_len_sentences"]
    secs = train_stats.get("chapter_duration_sec", {})
    return {
        "fixed_window_sentences": int(round(seg["median"])),
        "fixed_window_seconds": int(round(secs["median"])) if secs.get("n") else None,
        "min_segment_sentences": max(2, int(round(seg["p10"]))),
        "mean_segment_len_sentences": seg["mean"],
        "boundary_rate": train_stats["boundary_rate"],
    }


def to_markdown(stats_by_split: dict[str, dict], rec: dict | None = None) -> str:
    rows = [
        ("Videos", lambda s: f"{s['videos']:,}"),
        ("Hours", lambda s: f"{s['hours']:.0f}" if s.get("hours") else "–"),
        ("Sentences", lambda s: f"{s['sentences_total']:,}"),
        ("Sentences / video (median)", lambda s: f"{s['sentences_per_video']['median']:.0f}"),
        ("Segments / video (mean ± sd)", lambda s: f"{s['segments_per_video']['mean']:.1f} ± {s['segments_per_video']['std']:.1f}"),
        ("Segment length, sentences (median [p10, p90])", lambda s: "{median:.0f} [{p10:.0f}, {p90:.0f}]".format(**s["segment_len_sentences"])),
        ("Sentence length, words (median)", lambda s: f"{s['sentence_len_words']['median']:.0f}"),
        ("Title length, words (median)", lambda s: f"{s['title_len_words'].get('median', 0):.0f}"),
        ("Boundary rate (boundaries / gaps)", lambda s: f"{100 * s['boundary_rate']:.2f}%"),
        ("Channels", lambda s: f"{s['channels']:,}"),
        ("Videos with title/segment count mismatch", lambda s: f"{s['title_count_mismatch_videos']:,}"),
    ]
    splits = list(stats_by_split)
    lines = ["| Statistic | " + " | ".join(splits) + " |", "|---|" + "---|" * len(splits)]
    for name, fn in rows:
        cells = []
        for sp in splits:
            try:
                cells.append(fn(stats_by_split[sp]))
            except (KeyError, TypeError):
                cells.append("–")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    if rec:
        md += "\n\n**Derived from train split:** " + ", ".join(f"`{k}` = {v:.4g}" if isinstance(v, float) else f"`{k}` = {v}" for k, v in rec.items())
    return md + "\n"


def plot(videos_by_split: dict[str, list[YTSegVideo]], out_dir: str | Path) -> list[Path]:
    """Histograms for the report. Requires matplotlib (``pip install -e .[eval]``)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    specs = [
        ("segment_len_sentences", "Segment length (sentences)", lambda v: [e - s for s, e in v.segment_spans()]),
        ("segments_per_video", "Segments per video", lambda v: [v.n_segments]),
        ("sentences_per_video", "Sentences per video", lambda v: [len(v.sentences)]),
    ]
    for key, label, fn in specs:
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for split, vids in videos_by_split.items():
            xs = [x for v in vids for x in fn(v)]
            if xs:
                hi = np.percentile(xs, 99)
                ax.hist([x for x in xs if x <= hi], bins=40, alpha=0.55, density=True, label=split)
        ax.set_xlabel(label)
        ax.set_ylabel("density")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        p = out_dir / f"{key}.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths.append(p)
    return paths


def run_eda(processed_dir: str | Path, out_dir: str | Path, splits=("train", "val", "test"), make_plots=True) -> dict:
    from lecture_navigator.utils.io import write_json

    processed_dir, out_dir = Path(processed_dir), Path(out_dir)
    videos = {sp: load_videos(processed_dir / f"ytseg_{sp}.jsonl") for sp in splits if (processed_dir / f"ytseg_{sp}.jsonl").exists()}
    if not videos:
        raise FileNotFoundError(f"no ytseg_*.jsonl in {processed_dir}; run the `prepare` stage of scripts/run.py first")
    stats = {sp: describe(v) for sp, v in videos.items()}
    rec = recommendations(stats["train"]) if "train" in stats else None
    result: dict = {"splits": stats, "recommendations": rec}
    write_json(out_dir / "ytseg_eda.json", result)
    (out_dir / "ytseg_eda.md").write_text(to_markdown(stats, rec))
    if make_plots:
        try:
            result["plots"] = [str(p) for p in plot(videos, out_dir)]
        except ImportError:
            result["plots"] = []
    return result

