# Interfaces between Bijay and Abhishek

These are the hand-over points from proposal §7. Change them only by agreement.

## 1. Data Abhishek provides (weeks 11–12) → Bijay trains on it

All under `data/processed/` (git-ignored).

**Boundary classifier**: `ytseg_{train,val,test}.jsonl`, one video per line:

```json
{"video_id": "abc123", "sentences": ["First sentence.", "Second ..."], "labels": [1, 0, 0, 1, ...]}
```

`labels[i] == 1` iff sentence *i* is the first sentence of a new chapter (`labels[0]` is 1).
`len(sentences) == len(labels)`. Long videos may be split into overlapping windows, but then
keep `video_id` + an `offset` field so the evaluator can stitch predictions back.

**Title generator**: `ytseg_titles_{train,val,test}.jsonl`:

```json
{"text": "segment text ...", "title": "creator-written chapter title"}
```

**Evaluation lectures**: `data/eval/transcripts/<lecture_id>.json` matching `schemas.Transcript`:

```json
{"lecture_id": "6.034-lec3", "video_url": "https://...", "sentences": [{"text": "...", "start": 12.3, "end": 15.8}]}
```

**Queries**: `data/eval/queries_{dev,test}.jsonl`:

```json
{"query_id": "q01", "lecture_id": "6.034-lec3", "query": "how does gradient descent update weights", "answer_start": 312.0, "answer_end": 368.0}
```

## 2. Models Bijay provides (weeks 13–14) → Abhishek evaluates

| Artifact | Location | Use |
|---|---|---|
| Boundary classifier | `outputs/boundary/best/` | `BoundaryPredictor(dir).boundary_probs(sentences)` then `pick_boundaries(probs, threshold, min_len, local_window)` → list of segment-start sentence indices |
| Title generator | `outputs/title/best/` | `TitleGenerator(dir).generate(list_of_segment_texts)` |
| Retrievers | `lecture_navigator.retrieval.*` | all implement `Retriever` (`index(segments)`, `search(query, top_k)`) |
| Full pipeline | `lecture_navigator.pipeline.LectureNavigator` | `process_lecture(transcript)`, `search(query, lecture_id, top_k, method)` |

`LectureNavigator.add_segments(lecture_id, segments)` lets the segmentation→retrieval ablation
inject fixed-window segments (Abhishek's baseline) in place of learned ones.

## 3. Implemented by Abhishek (consumed by Bijay's code and the evaluator)

| Component | Import | Contract |
|---|---|---|
| BM25 baseline | `retrieval.bm25.BM25Retriever` | `Retriever` protocol; indexes `title + text`; used by `bm25` and `hybrid` |
| Raw-transcript keyword search | `retrieval.bm25.KeywordSearchRetriever.from_transcript(t)` | `Retriever` over one-sentence units; literal matching; no result if no overlap |
| Segmenter protocol | `segmentation.baselines.base.Segmenter` | `.segment(sentences, times=None) -> list[int]` sorted starts beginning with 0 (same as `pick_boundaries`) |
| Baselines | `segmentation.baselines.{FixedWindowSegmenter, TextTilingSegmenter, EmbeddingSimilaritySegmenter}` | `build_segmenter(name, **params)` |
| Learned-model adapter | `segmentation.baselines.LearnedSegmenter(model_dir, threshold, min_len, local_window)` | wraps `BoundaryPredictor` + `pick_boundaries`; caches probabilities for threshold sweeps |
| TF-IDF titles | `titling.tfidf.TfidfTitleGenerator().generate(texts)` | same signature as `TitleGenerator.generate` |
| Windowed files (optional) | `data.ytseg.window_video` / `stitch_window_probs` | rows carry `video_id` + `offset`; stitching averages overlaps |

Additional on-disk outputs: `data/processed/ytseg_test_{wt,wl}.jsonl` (ASR variants, same schema),
`data/processed/manifest.json` (label-convention decision + checksums),
`outputs/results/*` (tables as .md/.csv/.tex + JSON with CIs), `outputs/results/test_ledger.jsonl`.

## 4. REST API (plugin ↔ backend)

| Method | Path | Body → Response |
|---|---|---|
| GET | `/health` | → `{status, lectures: {id: n_segments}}` |
| POST | `/lectures?titles=true` | `Transcript` → `list[Segment]` (segments, titled and indexed) |
| GET | `/lectures/{id}/segments` | → `list[Segment]` |
| POST | `/search` | `{query, lecture_id?, top_k?, method?}` → `{query, method, latency_ms, results: [{rank, score, segment: {start, end, title, text, ...}}]}` |

The plugin seeks the player to `results[0].segment.start`. CORS is open for the demo.
Titles are model-generated: the UI should label them "auto-generated" (proposal Risk 4).
