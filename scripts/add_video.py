#!/usr/bin/env python
"""Add your own video to the Lecture Navigator demo in one command.

    .venv/bin/python scripts/add_video.py ~/Videos/my_lecture.mp4 --title "My lecture"

It copies the video to data/my_videos/, transcribes it with Whisper, splits it into chapters and
search units with the boundary classifier, writes T5 titles, adds it to the search index, and puts it
in plugin/my-config.json (your private page config, not tracked by git). Then restart the demo:

    make serve-plugin PY=.venv/bin/python
    open http://127.0.0.1:8080/plugin/?config=my-config.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from lecture_navigator.asr.whisper import WhisperConfig, WhisperTranscriber  # noqa: E402
from lecture_navigator.pipeline import LectureNavigator  # noqa: E402
from lecture_navigator.utils.config import load_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MY = ROOT / "data" / "my_videos"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="path to a video or audio file (mp4, mkv, mov, mp3, wav, ...)")
    ap.add_argument("--title", help="shown in the lecture menu (default: the file name)")
    ap.add_argument("--id", help="short id without spaces (default: from the file name)")
    ap.add_argument("--course", default="My videos")
    ap.add_argument("--whisper", default="small", help="tiny | base | small | medium | large-v3")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    a = ap.parse_args()

    src = Path(a.video).expanduser().resolve()
    if not src.exists():
        raise SystemExit(f"no such file: {src}")
    vid = a.id or re.sub(r"[^A-Za-z0-9._-]+", "-", src.stem).strip("-").lower()
    title = a.title or src.stem
    MY.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() in (".mp4", ".webm", ".mp3", ".wav", ".m4a"):
        dst = MY / f"{vid}{src.suffix.lower()}"
        if dst != src:
            shutil.copy2(src, dst)
    else:  # browsers don't reliably play .mkv/.mov/.avi: repackage as .mp4 (no re-encoding, so it is fast and lossless)
        dst = MY / f"{vid}.mp4"
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-map", "0:v:0", "-map", "0:a:0", "-c", "copy",
               "-movflags", "+faststart", str(dst)]
        if subprocess.run(cmd).returncode != 0:  # codec not allowed in mp4: re-encode instead
            subprocess.run(cmd[:10] + ["-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", "-movflags", "+faststart", str(dst)], check=True)
    print(f"[1/4] video -> {dst.relative_to(ROOT)}")

    print(f"[2/4] transcribing with Whisper-{a.whisper} (a 1-hour video takes a few minutes on the GPU)...")
    transcript, _ = WhisperTranscriber(WhisperConfig(model=a.whisper)).transcribe(dst, vid)
    tpath = MY / f"{vid}.json"
    tpath.write_text(transcript.model_dump_json())
    print(f"      {len(transcript.sentences)} sentences -> {tpath.relative_to(ROOT)}")

    print("[3/4] chapters + search units + titles...")
    cfg = load_config(a.config)
    nav = LectureNavigator(cfg)
    for key, loader in (("index_path", nav.load_index), ("chapters_index_path", nav.load_chapters)):
        if cfg.get(key) and (ROOT / cfg[key]).exists():
            loader(ROOT / cfg[key])
    segs = nav.process_lecture(transcript)
    nav.save_index(ROOT / cfg["index_path"])
    if cfg.get("chapters_index_path"):
        nav.save_chapters(ROOT / cfg["chapters_index_path"])
    chapters = nav.chapters.get(vid, [])
    print(f"      {len(segs)} search units, {len(chapters)} chapters:")
    for c in chapters:
        print(f"        {int(c.start) // 60:>3}:{int(c.start) % 60:02d}  {c.title}")

    print("[4/4] adding to plugin/my-config.json")
    my_cfg = ROOT / "plugin" / "my-config.json"
    page = json.loads((my_cfg if my_cfg.exists() else ROOT / "plugin" / "ocw-config.json").read_text())
    page["lectures"] = [x for x in page["lectures"] if x["lecture_id"] != vid]
    page["lectures"].insert(0, {
        "lecture_id": vid, "title": title, "number": "", "course": a.course, "term": "", "lecturer": "",
        "video": {"type": "html5", "src": f"../data/my_videos/{dst.name}", "captions": ""},
        "transcript_url": f"../data/my_videos/{tpath.name}", "credit": "",
    })
    my_cfg.write_text(json.dumps(page, indent=2))
    print("\nDone. (Re)start the demo and open your video:")
    print("  make serve-plugin PY=.venv/bin/python")
    print(f"  http://127.0.0.1:8080/plugin/?config=my-config.json&lecture={vid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
