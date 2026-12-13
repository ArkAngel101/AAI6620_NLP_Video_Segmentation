#!/usr/bin/env python
"""Transcribe the MIT OCW evaluation lectures with Whisper (word timestamps, cached).

Reads data/eval/lectures.yaml; for each lecture uses ``audio_path`` or downloads
``download_url`` (OCW / Internet Archive direct .mp4) to data/eval/media/, then writes
data/eval/transcripts/<lecture_id>.json (schemas.Transcript) + a run log.

    python scripts/transcribe.py --model small                 # Colab T4: ~2-4 min per lecture
    python scripts/transcribe.py --model small --only 6.006-f20-lec05
    python scripts/transcribe.py --audio talk.mp3 --lecture-id demo --video-url https://...

Licence gate: lectures that FAIL ``scripts/eval_set.py check-licenses`` are not transcribed.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import urllib.request
from pathlib import Path

from lecture_navigator.asr.whisper import WhisperConfig, WhisperTranscriber
from lecture_navigator.data.eval_set import check_licenses, load_manifest
from lecture_navigator.utils.cli import setup_logging
from lecture_navigator.utils.io import write_json

log = logging.getLogger("transcribe")


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("downloading %s", url)
    req = urllib.request.Request(url, headers={"User-Agent": "lecture-navigator/0.1 (course project)"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(dest)
    return dest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/eval/lectures.yaml")
    ap.add_argument("--out", default="data/eval/transcripts")
    ap.add_argument("--media-dir", default="data/eval/media")
    ap.add_argument("--cache-dir", default="data/cache/asr")
    ap.add_argument("--model", default="small")
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--initial-prompt", help="domain vocabulary hint, e.g. 'eigenvalue, backpropagation'")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--audio", help="single file mode (no manifest)")
    ap.add_argument("--lecture-id")
    ap.add_argument("--video-url")
    ap.add_argument("--skip-license-check", action="store_true")
    a = ap.parse_args(argv)
    setup_logging()

    tr = WhisperTranscriber(WhisperConfig(model=a.model, beam_size=a.beam_size, initial_prompt=a.initial_prompt), cache_dir=a.cache_dir)
    out = Path(a.out)

    if a.audio:
        if not a.lecture_id:
            raise SystemExit("--lecture-id is required with --audio")
        t, meta = tr.transcribe(a.audio, a.lecture_id, a.video_url)
        write_json(out / f"{t.lecture_id}.json", t.model_dump())
        print(f"{t.lecture_id}: {len(t.sentences)} sentences, {meta['duration'] / 60:.1f} min")
        return 0

    lectures = load_manifest(a.manifest)
    audit = {r["lecture_id"]: r for r in check_licenses(lectures)[0]}
    log_rows = []
    for lec in lectures:
        if a.only and lec.lecture_id not in a.only:
            continue
        if audit[lec.lecture_id]["status"] != "PASS" and not a.skip_license_check:
            log.error("%s: licence check FAILED (%s) -- not transcribing", lec.lecture_id, audit[lec.lecture_id]["issues"])
            continue
        if lec.audio_path:
            media = Path(lec.audio_path)
        elif lec.download_url:
            suffix = Path(lec.download_url.split("?")[0]).suffix or ".mp4"
            media = download(lec.download_url, Path(a.media_dir) / f"{lec.lecture_id}{suffix}")
        else:
            log.error("%s: no audio_path or download_url", lec.lecture_id)
            continue
        t, meta = tr.transcribe(media, lec.lecture_id, lec.video_url or None)
        write_json(out / f"{lec.lecture_id}.json", t.model_dump())
        log_rows.append({"lecture_id": lec.lecture_id, "sentences": len(t.sentences), **{k: meta[k] for k in ("model", "duration", "seconds")}})
        print(f"{lec.lecture_id}: {len(t.sentences)} sentences, {meta['duration'] / 60:.1f} min audio, {meta['seconds']:.0f}s")
    write_json(out / "_transcription_log.json", log_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
