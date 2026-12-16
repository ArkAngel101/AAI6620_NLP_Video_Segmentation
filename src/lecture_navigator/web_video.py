"""Index a video from a web page URL (YouTube and the ~1,800 other sites yt-dlp supports).

Used by the Chrome extension through the API (`POST /videos`, `GET /videos/{key}`):
URL -> audio (yt-dlp) -> Whisper transcript (cached) -> chapters + search units + T5 titles.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path

from lecture_navigator.schemas import Transcript

log = logging.getLogger(__name__)
CACHE = Path("data/cache/web")


def _key(info: dict) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", f"{info.get('extractor_key', 'web')}-{info['id']}").lower()


def probe(url: str) -> dict:
    """Video id / title / duration without downloading."""
    import yt_dlp

    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noplaylist": True, "skip_download": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    return {"key": _key(info), "title": info.get("title") or info["id"], "duration": info.get("duration")}


def fetch_transcript(url: str, key: str, whisper_model: str = "small", progress=lambda s: None) -> Transcript:
    """Transcript for the video at `url`, cached under data/cache/web/<key>.json."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cached = CACHE / f"{key}.json"
    if cached.exists():
        return Transcript.model_validate_json(cached.read_text())
    import yt_dlp

    from lecture_navigator.asr.whisper import WhisperConfig, WhisperTranscriber

    progress("downloading audio")
    opts = {"quiet": True, "no_warnings": True, "noplaylist": True, "format": "bestaudio/best",
            "outtmpl": str(CACHE / f"{key}.%(ext)s")}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        audio = Path(ydl.prepare_filename(info))
    progress("transcribing speech (about 1 min per hour of video on a GPU)")
    transcript, _ = WhisperTranscriber(WhisperConfig(model=whisper_model)).transcribe(audio, key, video_url=url)
    cached.write_text(transcript.model_dump_json())
    audio.unlink(missing_ok=True)  # keep only the transcript
    return transcript


class VideoJobs:
    """Background indexing jobs, one per video key; status is polled by the extension."""

    def __init__(self, nav):
        self.nav = nav
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()  # one GPU job at a time

    def status(self, key: str) -> dict | None:
        if key in self.jobs:
            return self.jobs[key]
        if key in self.nav.segments:  # indexed earlier in this process (or from the saved index)
            return self._done(key, title=key)
        return None

    def _done(self, key: str, title: str) -> dict:
        return {"key": key, "title": title, "state": "ready", "message": "ready",
                "segments": len(self.nav.segments.get(key, [])), "chapters": len(self.nav.chapters.get(key, []))}

    def start(self, url: str) -> dict:
        info = probe(url)
        key = info["key"]
        st = self.status(key)
        if st and st["state"] in ("ready", "working"):
            return st
        job = {"key": key, "title": info["title"], "duration": info["duration"], "state": "working",
               "message": "queued", "started": time.time()}
        self.jobs[key] = job
        threading.Thread(target=self._run, args=(url, job), daemon=True).start()
        return job

    def _run(self, url: str, job: dict) -> None:
        try:
            with self.lock:
                tr = fetch_transcript(url, job["key"], progress=lambda m: job.update(message=m))
                if not tr.sentences:
                    raise ValueError("no speech found in this video")
                job["message"] = "finding chapters and writing titles"
                self.nav.process_lecture(tr)
            job.update(self._done(job["key"], job["title"]), seconds=round(time.time() - job["started"], 1))
        except Exception as e:  # report to the extension instead of crashing the server
            log.exception("indexing %s failed", url)
            job.update(state="error", message=str(e)[:300])
