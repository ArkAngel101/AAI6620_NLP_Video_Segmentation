# Plugin (OWNER: Abhishek)

Single-page demo, no build step, no dependencies: `lecture-navigator.js` (ES module) +
`lecture-navigator.css`. It POSTs the query to the FastAPI backend (`POST /search`, see
`docs/interfaces.md`), seeks the player to `results[0].segment.start`, lists ranked results
(time + title + excerpt), and draws topic-boundary ticks and a chapter list from
`GET /lectures/{id}/segments`. Titles carry an **auto** badge and the chapter list says
boundaries are auto-generated (proposal Risk 4).

## Run the demo
```bash
python scripts/run.py --config configs/eval.yaml --profile dev    # builds outputs/index.json (baseline_index)
python scripts/serve_plugin.py --config configs/eval.yaml          # page + search API (at /api) on one port
open "http://127.0.0.1:8080/plugin/?config=ocw-config.json"
```
Edit `demo-config.json`: one entry per lecture with `video` either
`{"type": "youtube", "url": "https://www.youtube.com/watch?v=..."}` (OCW lectures are on YouTube)
or `{"type": "html5", "src": "…mp4", "captions": "…vtt"}`. Set `method` to `bm25` (CPU, no
downloads), `dense`, `dense_rerank` or `hybrid`.

## Embed in another page
```html
<link rel="stylesheet" href="lecture-navigator.css">
<video id="v" controls src="lecture.mp4"></video>
<div id="ticks"></div><div id="nav"></div>
<script type="module">
  import { mountNavigator, Html5Player } from "./lecture-navigator.js";
  mountNavigator(document.getElementById("nav"), {
    apiBase: "/api", lectureId: "6.006-f20-lec05",
    player: new Html5Player(document.getElementById("v")), timeline: document.getElementById("ticks"),
  });
</script>
```

## Behaviour worth knowing
- Serve the page with `scripts/serve_plugin.py`, **not** `python -m http.server`: the latter ignores
  HTTP Range requests, and Chrome then cannot seek inside a local `.mp4` (jumps snap back to 0 s).
- A new query aborts the previous request (`AbortController`); requests time out after 8 s with a
  visible error. Errors use `role="alert"`; result counts use one polite live region.
- Results and chapters are native `<button>`s in ordered lists: keyboard and screen-reader
  operable without custom key handling.
- `?mode=baseline` swaps in the control condition (literal find-in-transcript, needs
  `transcript_url`) for the user test — see `USER_TEST.md`.
