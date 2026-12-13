#!/usr/bin/env python
"""ASR-noise experiment.

Mode ``ytseg`` (CPU, no transcription needed): YTSeg's reference transcripts vs its bundled
Whisper-tiny (wt) / Whisper-large (wl) transcripts -> WER, segmentation and retrieval deltas.

    python scripts/prepare_ytseg.py --source hf --splits test --variants ref wt wl
    python scripts/asr_noise.py ytseg --variants wt wl --max-videos 300

Mode ``retranscribe`` (GPU, optional): add a Whisper-base (or small) variant from YTSeg audio
for the same seeded subset, then rerun ``ytseg`` with ``--variants wbase``.

    python scripts/asr_noise.py retranscribe --model base --n 100
    python scripts/asr_noise.py ytseg --variants wbase wt wl

Mode ``ocw``: per-lecture WER of our Whisper transcripts against OCW's own transcripts,
broken down by the (optional, publicly self-described) speaker_accent field.

    python scripts/asr_noise.py ocw
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

from lecture_navigator.asr.noise import match_videos, ocw_wer, retranscribe_ytseg, run_degradation
from lecture_navigator.data.ytseg import load_videos
from lecture_navigator.evaluation.factories import make_segmenter
from lecture_navigator.evaluation.tables import write_table
from lecture_navigator.utils.cli import checkpoint_exists, setup_logging
from lecture_navigator.utils.config import load_config
from lecture_navigator.utils.io import write_csv, write_json

log = logging.getLogger("asr_noise")


def _retriever_factory(name: str, cfg: dict):
    if name == "bm25":
        from lecture_navigator.retrieval.bm25 import BM25Retriever

        return BM25Retriever
    from lecture_navigator.evaluation.factories import RetrieverBank

    bank = RetrieverBank(cfg["retrieval"])
    return lambda: bank.build(name)


def cmd_ytseg(a, cfg) -> int:
    ncfg = cfg["asr_noise"]
    processed = Path(cfg["paths"]["processed"])
    ref_all = load_videos(processed / "ytseg_test.jsonl")
    seg_names = a.segmenters or ncfg["segmenters"]
    segmenters = {}
    for s in seg_names:
        if s == "learned" and not checkpoint_exists(cfg["segmentation"]["methods"]["learned"]["model_dir"]):
            log.warning("skipping learned segmenter (no checkpoint)")
            continue
        segmenters[s] = make_segmenter(s, cfg)
    out = Path(cfg["out_dir"])
    table, results = [], {}
    for variant in a.variants or ncfg["variants"]:
        path = processed / f"ytseg_test_{variant}.jsonl"
        if not path.exists():
            log.error("missing %s (run prepare_ytseg.py --variants ref %s, or retranscribe)", path, variant)
            continue
        pairs = match_videos(ref_all, load_videos(path))
        m = a.max_videos or ncfg.get("max_videos")
        if m and m < len(pairs):
            pairs = random.Random(cfg["seed"]).sample(pairs, m)
        log.info("variant %s: %d paired videos", variant, len(pairs))
        res = run_degradation(pairs, segmenters, _retriever_factory(a.retriever or ncfg["retriever"], cfg), n_boot=a.n_boot or 5000, seed=cfg["seed"])
        write_csv(out / f"asr_noise_{variant}_per_video.csv", res.pop("per_video"))
        results[variant] = res
        for s, r in res["segmentation"].items():
            rr = res["retrieval"].get(s, {})
            table.append({
                "system": f"{variant} / {s}", "WER": res["corpus_wer"],
                "WD ref": r["windowdiff"]["ref"], "WD asr": r["windowdiff"]["asr"],
                "ΔWD": f"{r['windowdiff']['delta_asr_minus_ref']['mean_diff']:+.3f} [{r['windowdiff']['delta_asr_minus_ref']['low']:+.3f}, {r['windowdiff']['delta_asr_minus_ref']['high']:+.3f}]",
                "ΔMRR (title→seg)": f"{rr['rr']['delta_asr_minus_ref']['mean_diff']:+.3f} [{rr['rr']['delta_asr_minus_ref']['low']:+.3f}, {rr['rr']['delta_asr_minus_ref']['high']:+.3f}]" if rr else "–",
                "ρ(WER, ΔWD)": r["spearman_wer_vs_delta_wd"]["rho"],
            })
        if "gold" in res["retrieval"]:
            g = res["retrieval"]["gold"]["rr"]["delta_asr_minus_ref"]
            table.append({"system": f"{variant} / gold segments", "WER": res["corpus_wer"], "ΔMRR (title→seg)": f"{g['mean_diff']:+.3f} [{g['low']:+.3f}, {g['high']:+.3f}]"})
    write_json(out / "asr_noise.json", results)
    md = write_table(out / "asr_noise", table, ["WER", "WD ref", "WD asr", "ΔWD", "ΔMRR (title→seg)", "ρ(WER, ΔWD)"],
                     caption="ASR noise on YTSeg test: reference captions vs Whisper transcripts (Δ = ASR − ref, paired bootstrap 95% CI)", bold_best=False)
    spk = {v: r["by_speaker_category"] for v, r in results.items()}
    print(md)
    print("WER by speaker_category:", spk)
    return 0


def cmd_retranscribe(a, cfg) -> int:
    processed = Path(cfg["paths"]["processed"])
    ref = load_videos(processed / "ytseg_test.jsonl")
    n = retranscribe_ytseg(ref, processed / f"ytseg_test_w{a.model}.jsonl", whisper_model=a.model, n=a.n, seed=cfg["seed"])
    print(f"wrote {n} videos -> {processed / f'ytseg_test_w{a.model}.jsonl'}  (use --variants w{a.model})")
    return 0


def cmd_ocw(a, cfg) -> int:
    from lecture_navigator.data.eval_set import load_manifest, load_transcripts

    res = ocw_wer(load_manifest(cfg["paths"]["lectures"]), load_transcripts(cfg["paths"]["transcripts"]))
    out = Path(cfg["out_dir"])
    write_json(out / "asr_ocw_wer.json", res)
    if res["lectures"]:
        write_table(out / "asr_ocw_wer", [{"system": r["lecture_id"], "accent": r["speaker_accent"], "WER": r["wer"], "ref words": r["ref_words"]} for r in res["lectures"]],
                    ["accent", "WER", "ref words"], caption="Whisper WER per OCW lecture vs OCW transcripts (descriptive)", bold_best=False)
    print(res["by_accent"] or "no lectures with reference_transcript in the manifest")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/eval.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    y = sub.add_parser("ytseg")
    y.add_argument("--variants", nargs="+")
    y.add_argument("--segmenters", nargs="+")
    y.add_argument("--retriever")
    y.add_argument("--max-videos", type=int)
    y.add_argument("--n-boot", type=int)
    r = sub.add_parser("retranscribe")
    r.add_argument("--model", default="base")
    r.add_argument("--n", type=int, default=100)
    sub.add_parser("ocw")
    a = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(a.config)
    return {"ytseg": cmd_ytseg, "retranscribe": cmd_retranscribe, "ocw": cmd_ocw}[a.cmd](a, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
