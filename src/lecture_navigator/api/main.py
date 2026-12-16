"""FastAPI backend: the retrieval API consumed by the JS plugin (Abhishek's plugin/ folder).

Run:  uvicorn lecture_navigator.api.main:app --reload     (or scripts/serve.py)
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from lecture_navigator.pipeline import LectureNavigator
from lecture_navigator.schemas import SearchRequest, SearchResponse, Segment, Transcript

state: dict = {}


class VideoRequest(BaseModel):
    url: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    nav = LectureNavigator.from_config(os.environ.get("LN_CONFIG", "configs/pipeline.yaml"))
    index_path = nav.cfg.get("index_path")
    if index_path and os.path.exists(index_path):
        nav.load_index(index_path)
        # build the default all-lectures index now, so the first query is not slowed by encoding
        nav.search("warm-up", None, 1)
    chapters_path = nav.cfg.get("chapters_index_path")
    if chapters_path and os.path.exists(chapters_path):
        nav.load_chapters(chapters_path)
    state["nav"] = nav
    from lecture_navigator.web_video import VideoJobs

    state["jobs"] = VideoJobs(nav)
    yield
    state.clear()


app = FastAPI(title="Lecture Navigator", version="0.1.0", lifespan=lifespan)
# The demo plugin runs on a different origin (a study page), so allow CORS.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    nav = state["nav"]
    return {"status": "ok", "lectures": {k: len(v) for k, v in nav.segments.items()}}


@app.post("/lectures", response_model=list[Segment])
def index_lecture(transcript: Transcript, titles: bool = True):
    """Segment + title + index a transcript (sentences with timestamps)."""
    if not transcript.sentences:
        raise HTTPException(422, "transcript has no sentences")
    return state["nav"].process_lecture(transcript, generate_titles=titles)


@app.get("/lectures/{lecture_id}/segments", response_model=list[Segment])
def get_segments(lecture_id: str):
    """Chapters for display (coarse) when available; otherwise the search units."""
    nav = state["nav"]
    segs = nav.chapters.get(lecture_id) or nav.segments.get(lecture_id)
    if segs is None:
        raise HTTPException(404, f"lecture {lecture_id!r} not indexed")
    return segs


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    try:
        return state["nav"].search(req.query, req.lecture_id, req.top_k, req.method)
    except KeyError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


# ---- any web video (used by the Chrome extension in extension/) ---------------------------------
@app.post("/videos")
def index_video(req: VideoRequest):
    """Start indexing the video at a page URL (YouTube, Vimeo, ...); poll GET /videos/{key}."""
    try:
        return state["jobs"].start(req.url)
    except Exception as e:  # unsupported site, private video, no network, ...
        raise HTTPException(422, f"cannot read a video from this page: {str(e)[:200]}") from e


@app.get("/videos/{key}")
def video_status(key: str):
    st = state["jobs"].status(key)
    if st is None:
        raise HTTPException(404, f"video {key!r} not indexed")
    return st
