# Lecture Navigator: Chrome extension

Search inside **any** video on YouTube (and most other video sites) in your own words, and jump
to the moment it's explained.

The extension is only the user interface. The AI runs on your own computer: Whisper speech
recognition, our boundary classifier, the T5 title generator and the search models.

## 1. Start the backend (every time you want to use it)

```bash
cd ~/Study/NU_Project/NLP/AAI6620_NLP_Video_Segmentation
.venv/bin/python scripts/serve.py          # runs at http://127.0.0.1:8000, Ctrl+C to stop
```

## 2. Install the extension (once)

1. Open `chrome://extensions` in Chrome.
2. Turn on **Developer mode** (top-right switch).
3. Click **Load unpacked** and choose this `extension/` folder.
4. Optional: pin it with the puzzle-piece icon. Clicking the icon shows whether the backend is
   connected.

## 3. Use it

1. Open any video page, e.g. a lecture on YouTube.
2. Click the purple **🔎 Lecture Navigator** button in the bottom-right corner.
3. The first time for each video, the backend downloads the audio and processes it. This takes
   about 1 minute per hour of video on a GPU (several minutes on a CPU). After that it's instant,
   because the transcript is cached.
4. Type a question, e.g. "how do kernels work", and press **Search**. The video jumps to the best
   match. Click any result or chapter to jump there.

## What works

* **YouTube, Vimeo, and the [~1,800 sites supported by yt-dlp](https://github.com/yt-dlp/yt-dlp/blob/master/supportedsites.md).**
  The backend fetches the audio from the page URL.
* Best for English speech such as lectures, tutorials and talks.
* Not supported: videos behind a login or paywall (Canvas, Zoom cloud recordings, Netflix), DRM
  content and live streams. For files on your computer, use `scripts/add_video.py` and the demo page.

## How it works

`content.js` adds the panel to pages with a `<video>`. `background.js` sends requests to the local
backend, so web pages never contact localhost directly. The backend endpoints are:

* `POST /videos {url}` starts indexing: yt-dlp audio, then the Whisper transcript (cached in
  `data/cache/web/`), then chapters, search units and titles.
* `GET /videos/{key}` reports progress.
* `GET /lectures/{key}/segments` returns the chapters.
* `POST /search` ranks segments (dense retrieval + cross-encoder rerank).
