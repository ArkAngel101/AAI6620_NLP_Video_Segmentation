---
title: "Lecture Navigator: Topic Segmentation and Semantic Search for Lecture Video"
subtitle: "AAI6620 Applied Natural Language Processing — Group 9 Final Project Report"
author: "Abhishek Thadem, Bijay Chhetri — Faculty: Prof. Mitch Harris"
date: "December 16, 2026"
geometry: margin=2.2cm
fontsize: 11pt
colorlinks: true
---

# Abstract

Students reviewing recorded lectures need to find the moment a concept is explained, but keyword
search misses paraphrases and most lecture videos have no chapters. Lecture Navigator takes a
lecture's audio and a natural-language query and returns timestamped, titled topic segments ranked
for the query, then seeks the video player to the best match. The pipeline chains Whisper ASR, a
fine-tuned MiniLM sentence-gap boundary classifier, a fine-tuned T5-small title generator and dense
retrieval with cross-encoder reranking, served by FastAPI to a JavaScript player widget. On the
YTSeg test split (1,448 videos) the boundary classifier reaches WindowDiff 0.336 and Pk 0.320 versus
0.479 / 0.438 for the best unsupervised baseline, with 3.7× the boundary F1; T5 titles reach ROUGE-L
0.392 versus 0.161 for TF-IDF keywords. On a new MIT OpenCourseWare query set (8 lectures, 172
queries with time-range answers), the best system on the held-out test queries, 71-second windows
with dense retrieval and reranking, finds the right moment first in 64.8% of queries (MRR 0.737)
versus 45.9% (MRR 0.576) for transcript keyword search, a significant gain. Segmentation tuned for
chapter accuracy is too coarse for seeking; re-tuned on development queries, learned segments are the
best retrieval units on dev (MRR 0.655 vs 0.606 for fixed windows). ASR noise costs little: Whisper
transcripts raise the classifier's WindowDiff by only about 0.01.

# 1. Problem and motivation

A student who wants to re-watch "how gradient descent updates the weights" in a one-hour recording
has two options today: scrub the timeline, or search the transcript for a keyword. Keyword search
fails on paraphrase ("step size" vs "learning rate"), and most educational videos have no
creator-written chapters. Lecture Navigator combines three NLP tasks to close that gap:

* **Topic segmentation**: split the transcript into coherent sub-topics with start times.
* **Title generation**: give each segment a short, human-readable title.
* **Semantic retrieval**: rank segments for a free-text query and jump to the best start time.

**Input:** the lecture audio and a natural-language query. **Output:** (1) timestamped, titled
segments and (2) a ranked list of segments for the query, with the player seeked to the top result.
A secondary research question is how speech-recognition errors propagate into segmentation and
retrieval.

# 2. Data

## 2.1 YTSeg (training and segmentation/title evaluation)

YTSeg (Retkowski & Waibel, 2024) contains English YouTube videos with sentence-aligned transcripts
and creator-written chapters (CC BY-NC-SA 4.0). We use the published splits unchanged.

| Statistic | train | val | test |
|---|---|---|---|
| Videos | 16,403 | 1,447 | 1,448 |
| Hours | 5,542 | 500 | 499 |
| Sentences | 3,211,072 | 286,753 | 289,936 |
| Sentences / video (median) | 113 | 115 | 113 |
| Segments / video (mean ± sd) | 9.1 ± 5.4 | 9.2 ± 5.7 | 9.2 ± 5.8 |
| Segment length in sentences, median [p10, p90] | 11 [4, 48] | 11 [4, 48] | 11 [4, 49] |
| Title length, words (median) | 3 | 3 | 3 |
| Boundary rate (boundaries / gaps) | 4.16% | 4.18% | 4.11% |

: YTSeg statistics (our EDA, `outputs/eda/ytseg_eda.md`).

**Labels.** Chapters were converted to binary sentence labels, `labels[i] = 1` iff sentence *i*
opens a chapter. YTSeg does not document the convention of its binary targets, so labels were derived
from the `[CSTART] title [CEND]` markers in the reference text; they agree 100% with the
start-of-segment reading of the binary targets (`data/processed/manifest.json`). Boundaries are rare
(4.2% of gaps), which drives our class-imbalance handling (§3.2). Baseline hyper-parameters that need
a prior (fixed window of 11 sentences / 71 s, minimum segment length 4) come from the **train** split
only. Title pairs: 149,365 train, 13,371 val, 13,296 test.

## 2.2 MIT OpenCourseWare evaluation set (retrieval)

YTSeg has no search queries, so we built a retrieval test set from eight MIT OCW lectures
(7.9 hours; all CC BY-NC-SA 4.0, audited in `data/eval/license_audit.csv`), four computer science and
four mathematics/statistics, by ten lecturers:

| Lecture | Course | Topic |
|---|---|---|
| 6.006-f11-lec16 | Introduction to Algorithms | Dijkstra |
| 6.006-s20-lec21 | Introduction to Algorithms | Algorithms — Next Steps |
| 6.034-f10-lec16 | Artificial Intelligence | Support Vector Machines |
| 6.0002-f16-lec11 | Computational Thinking & Data Science | Introduction to Machine Learning |
| 18.650-f16-lec03 | Statistics for Applications | Parametric Inference |
| 18.650-f16-lec04 | Statistics for Applications | Parametric Inference (cont.), MLE |
| 18.065-s18-lec06 | Matrix Methods in Data Analysis | Singular Value Decomposition |
| 18.s096-iap23-lec01p2 | Matrix Calculus for ML | Derivatives as Linear Operators |

Audio was transcribed with faster-whisper `small` with word timestamps and split into sentences;
transcripts are cached. Against the official OCW transcripts the word error rate is 0.036–0.158 per
lecture (median ≈ 0.07; the matrix-calculus lecture with two speakers and heavy notation is the
outlier at 0.158).

**Queries.** We wrote **172 natural-language queries**, each with the time range in which the lecture
answers it, about three times the 60 planned. Queries are typed (lexical / paraphrase / conceptual)
so that keyword-friendly wording cannot dominate. They were split **50 dev / 122 test**, stratified by
lecture and frozen before any system was run. The OCW lectures were never used for training.

**Inter-annotator agreement.** A second annotator located the answers to 15 queries (two per
lecture, mixed types) blind, from neutral timestamped transcripts, without seeing the original answer
ranges. Agreement is **substantial: Cohen's κ = 0.706** over 5-second bins, with a mean span IoU of
**0.589** [0.481, 0.696]. Every pair of spans overlaps. The two annotators' start times fall within
±15 s of each other on 47% of the queries [20%, 73%], and the remaining 8 differ by 18–59 s, mostly
about where an explanation begins (the set-up sentence or the key statement). Humans therefore agree
on *where* an answer is, but a start-time tolerance of ±15 s is strict relative to human variation,
which makes our Hit@k numbers conservative. Disagreements were not adjudicated; the answer key
keeps the first annotator's ranges.

# 3. Methods

![Pipeline overview (offline: once per lecture; online: per query).](figures/pipeline.png){width=95%}

## 3.1 Baselines

| Stage | Baseline | Description |
|---|---|---|
| Segmentation | Fixed windows | every N = 11 sentences (YTSeg) / 71 s (OCW), the median train chapter |
| Segmentation | TextTiling (Hearst, 1997) | lexical-cohesion valleys between sentence blocks |
| Segmentation | Embedding dips | boundaries where the cosine similarity of adjacent Sentence-BERT windows drops |
| Titles | TF-IDF keywords | top-weighted terms of the segment (IDF fit on YTSeg train) |
| Retrieval | Keyword search | literal match on the raw transcript, returns the matching sentence's time (what students do today) |
| Retrieval | BM25 (Robertson & Zaragoza, 2009) | sparse lexical ranking of segments |

TextTiling and embedding-dip hyper-parameters (block size / window, cutoff, segment-count prior) were
grid-searched on YTSeg val by WindowDiff.

## 3.2 Boundary classifier (main segmentation model)

Segmentation is cast as binary classification of every gap between consecutive sentences. The input
for the gap before sentence *i* is the three sentences on each side joined by `[SEP]` (≤ 256 word
pieces). The encoder is **MiniLM-L12-H384** (33M parameters) with a two-class head, chosen over
BERT-base for speed. To counter the 4% positive rate we subsample negatives to 5 per positive within
each training video and weight the positive class by 2 in the cross-entropy loss. Training uses the
full YTSeg train split (≈ 781k gap examples): 3 epochs, batch 32, AdamW (lr 5e-5, weight decay 0.01,
6% warm-up), fp16, one RTX 5070 Ti, ≈ 1.5 h. The checkpoint with the best gap-level F1 on subsampled
validation gaps is kept (epoch 3, F1 0.619).

At inference a gap becomes a boundary if its probability is ≥ a threshold, it is the local maximum
within ±`local_window` sentences, and it is at least `min_len` sentences after the previous boundary.
These were tuned on 300 full **validation** videos by WindowDiff: threshold 0.5–0.95 × min_len
{3, 5, 8}. The selected threshold is 0.9 with min_len 3. The high value is expected, because training
on subsampled negatives with a positive weight inflates probabilities relative to the true base rate.

## 3.3 Title generator

**T5-small** (60M) is fine-tuned text-to-text: input `"generate title: " + segment text` (≤ 512
tokens), target the creator's chapter title. It is trained on 149,365 YTSeg train pairs for 3 epochs
(batch 16, lr 3e-4, fp32, ≈ 1.7 h); the best validation loss is at epoch 3 (2.386 → 2.311 → 2.296).
Decoding uses 4-beam search with at most 24 new tokens.

## 3.4 Retrieval

Segments are embedded with Sentence-BERT `all-MiniLM-L6-v2`; the query is scored by cosine
similarity (**dense**). **Dense + rerank** passes the top 20 candidates to the cross-encoder
`ms-marco-MiniLM-L-6-v2`. **Hybrid** fuses BM25 and dense rankings by reciprocal rank fusion (k = 60)
before the same rerank. A result counts as correct if the segment's start time lies within the
labelled answer range ±15 s (proposal Fig. 3).

## 3.5 Application

A FastAPI backend exposes `POST /lectures` (segment, title and index a transcript), `GET /lectures/{id}/segments`
and `POST /search` (ranked segments with start times and latency). A single-page JavaScript widget
sends the query, shows the ranked matches and the chapter list with tick marks on the timeline, and
sets the player's `currentTime` to the top result. Titles are labelled "auto-generated". Boundary
probabilities are computed once per lecture and used at two operating points (§5.3): coarse chapters
(threshold 0.9) for the chapter list and timeline ticks, and fine units (threshold 0.1) for search.
The page and API run on one port (`make serve-plugin`); a recorded walkthrough is in `docs/report/demo.mp4`. One sentence encoder is shared by all per-lecture indexes,
and the default index is built at start-up.

![The player widget: query "how do we build a confidence interval", ranked auto-titled segments, and the chapter bar under the video (MIT 18.650, Lecture 4).](figures/player.png){width=95%}

**Own videos.** `scripts/add_video.py` adds a local recording (any format ffmpeg reads) to the demo in
one command: it transcribes the audio, segments and titles it, and updates the index.

**Browser extension.** A Chrome extension (Manifest V3, `extension/`) brings the same search to videos
on YouTube and other sites supported by yt-dlp. It adds a floating panel to the page; on first use the
backend (`POST /videos`) downloads only the audio, transcribes it with Whisper, segments, titles and
indexes it in the background, and caches the result, so a 50-minute lecture is ready in under a minute
and later visits are instant. Queries go to the same `/search` endpoint and the result seeks the page's
own `<video>` element. API calls are relayed through the extension's service worker to the local
backend; no data leaves the user's machine apart from fetching the video's audio. Videos behind a login,
DRM-protected streams and live streams are not supported.

# 4. Evaluation protocol

* **Segmentation (YTSeg test):** strict boundary P/R/F1 (F1 within ±2 sentences as secondary), Pk
  and WindowDiff with k = half the mean reference segment length. 95% bootstrap CIs over documents
  (10,000 resamples). Our Pk/WindowDiff match `segeval` (unit-tested).
* **Titles (YTSeg test):** ROUGE-L (stemmed) and BERTScore F1 (roberta-large, baseline-rescaled) on
  2,000 sampled pairs; paired bootstrap for T5 vs TF-IDF; a blind 1–3 manual rating sheet was prepared but not completed (§5.2).
* **Retrieval (OCW):** Hit@1/3/5 and MRR@10 under the ±15 s rule, CIs by bootstrap over queries,
  paired bootstrap on reciprocal rank against keyword search with Holm correction. "Ceiling" is the
  share of queries for which *any* segment starts within range, an upper bound for Hit@k.
* **Discipline:** hyper-parameters are tuned on YTSeg val and the 50 dev queries only. Every test
  evaluation is appended to `outputs/results/test_ledger.jsonl`.

# 5. Results

## 5.1 Topic segmentation (YTSeg test, 1,448 videos)

| System | F1 | F1 ±2 | Pk ↓ | WindowDiff ↓ | Segs / video |
|---|---|---|---|---|---|
| Fixed windows | 0.056 | 0.266 | 0.525 | 0.605 | 18.7 |
| TextTiling | 0.084 | 0.288 | 0.446 | 0.485 | 9.3 |
| Embedding dips | 0.106 | 0.297 | 0.438 | 0.479 | 9.3 |
| **Boundary classifier (ours)** | **0.389** [0.371, 0.407] | **0.477** | **0.320** [0.312, 0.327] | **0.336** [0.328, 0.343] | 5.9 |
| Reference | – | – | – | – | 9.2 |

: Topic segmentation on YTSeg test (95% bootstrap CIs; full CIs in `segmentation_test.md`).

Both unsupervised baselines beat fixed windows (WindowDiff 0.479–0.485 vs 0.605), and the
embedding-based one is slightly better than lexical TextTiling. The fine-tuned classifier lowers
WindowDiff by 0.143 absolute (−30% relative) and Pk by 0.118 versus the best baseline, with 3.7× its
strict F1; all intervals are disjoint. Test results closely match validation (WindowDiff 0.336 vs
0.348), so threshold tuning did not over-fit. At the WindowDiff-optimal threshold the classifier
**under-segments** (5.9 vs 9.2 segments per video); a slightly lower threshold (0.85) has higher
strict F1 on val (0.386 vs 0.371).

## 5.2 Title generation (YTSeg test, 2,000 pairs)

| System | ROUGE-L | BERTScore F1 (rescaled) | Words |
|---|---|---|---|
| TF-IDF keywords | 0.161 [0.152, 0.169] | 0.117 [0.110, 0.125] | 4.2 |
| **T5-small (ours)** | **0.392** [0.374, 0.409] | **0.448** [0.434, 0.463] | 4.2 |
| Creator titles | – | – | 3.9 |

: Title generation on YTSeg test.

T5 beats TF-IDF by +0.231 ROUGE-L [0.214, 0.248] (paired bootstrap, p < 0.001; better on 1,124
titles, worse on 348, tied on 528). TF-IDF produces keyword lists ("Aldi, Onions, Bulk"); T5 produces
headline-style titles ("Bulk quantities", "Collar Jewelry"). On OCW lectures it gives titles such as
"Singular Value Decomposition", "Confidence Interval" and "Review of shortest paths", but it also copies
generic YouTube conventions ("Intro", "MIT OpenCourseWare" for the licence preamble). A blind 1–3
manual rating sheet (30 segments × 3 systems, shuffled, key kept separately) was prepared, but the
ratings were not completed in time, so title quality is supported by automatic metrics only.

## 5.3 Retrieval on MIT OCW

**Held-out test (122 queries, evaluated once).** This run happened before the boundary classifier was
trained, so it compares the baselines and fixed windows (selected rows; full table in
`retrieval_test.md`):

| System | Hit@1 | Hit@3 | Hit@5 | MRR | Ceiling | p50 latency |
|---|---|---|---|---|---|---|
| Keyword search (raw transcript) | 0.459 | 0.656 | 0.721 | 0.576 [0.502, 0.649] | – | 0.4 ms |
| TextTiling + hybrid | 0.393 | 0.525 | 0.549 | 0.470 | 0.656 | 164 ms |
| Embedding dips + hybrid | 0.418 | 0.574 | 0.607 | 0.501 | 0.738 | 180 ms |
| Fixed 71 s + BM25 | 0.516 | 0.713 | 0.803 | 0.638 | 0.992 | 0.1 ms |
| Fixed 71 s + dense | 0.508 | 0.779 | **0.861** | 0.660 | 0.992 | 4 ms |
| **Fixed 71 s + dense + rerank** | **0.648** | **0.787** | **0.861** | **0.737** [0.671, 0.802] | 0.992 | 126 ms |

: Retrieval on the OCW test queries (titles not used in ranking).

Dense retrieval with cross-encoder reranking finds the right moment first in 64.8% of queries versus
45.9% for keyword search (MRR +0.161, significant after Holm correction), with Hit@5 0.861. Reranking
is the single largest gain (Hit@1 0.508 → 0.648 over dense alone). The unsupervised segmenters *hurt*
retrieval, and the ceiling column explains why: with TextTiling only 65.6% of answers can be reached
by any segment start, because a sub-topic that begins mid-segment cannot be hit within ±15 s. All
latencies are far below the one-second target.

**Learned segmentation for retrieval (dev, 50 queries).** At the chapter-oriented operating point
(threshold 0.9) the classifier yields about 7 segments per lecture and a ceiling of only 0.26
(dense + rerank MRR 0.197). Tuning the operating point on the dev queries for search (threshold
0.1, min_len 3, local_window 2; about 81 segments per lecture, roughly 40 s each) raises the ceiling to 0.98:

| Threshold (min_len 3, lw 2) | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|---|
| Segments / lecture | 80.8 | 64.6 | 53.8 | 41.1 | 26.4 | 7.1 |
| Ceiling | 0.98 | 0.98 | 0.94 | 0.88 | 0.74 | 0.26 |
| Dense + rerank MRR | **0.655** | 0.639 | 0.600 | 0.534 | 0.452 | 0.197 |

: Learned-segmenter operating point for retrieval (OCW dev).

![Coverage ceiling and MRR versus boundary threshold on OCW dev; the dashed line is fixed 71 s windows with reranking.](figures/threshold_tradeoff.png){width=70%}

| System (dev, n = 50) | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| Keyword search | 0.44 | 0.60 | 0.68 | 0.538 [0.417, 0.657] |
| Fixed 71 s + dense + rerank | 0.50 | 0.66 | 0.74 | 0.606 [0.490, 0.723] |
| **Learned + dense + rerank** | **0.56** | **0.76** | 0.78 | **0.655** [0.544, 0.771] |
| Learned + BM25 | 0.56 | 0.72 | 0.78 | 0.657 [0.545, 0.773] |

: Segmentation → retrieval ablation on OCW dev.

At equal purpose, learned boundaries beat fixed windows on every cut-off, because their starts fall
at topical shifts. With 50 queries the intervals overlap, so this is indicative rather than
significant. Because the 122 test queries had already been used once, learned-segment retrieval is
reported on dev only. **Lesson:** one boundary model serves two purposes at two thresholds: coarse,
titled chapters for navigation (0.9) and fine, topic-aligned units for seeking (0.1). Segmentation
quality measured against chapters (WindowDiff) does not transfer directly to retrieval; ceiling
coverage does.

## 5.4 ASR noise (YTSeg test, 300 paired videos)

YTSeg provides Whisper-tiny (WER 0.144) and Whisper-large (WER 0.075) transcripts alongside the
reference captions.

| Transcript / segmenter | WD (captions) | WD (ASR) | ΔWD [95% CI] | ΔMRR, title → segment |
|---|---|---|---|---|
| Whisper-tiny / embedding dips | 0.481 | 0.472 | −0.009 [−0.021, +0.003] | −0.022 |
| Whisper-tiny / **classifier** | 0.335 | 0.346 | +0.011 [+0.000, +0.022] | −0.047 |
| Whisper-tiny / gold segments | – | – | – | −0.050 [−0.062, −0.038] |
| Whisper-large / **classifier** | 0.335 | 0.345 | +0.010 [+0.001, +0.019] | −0.030 |
| Whisper-large / gold segments | – | – | – | −0.016 [−0.024, −0.007] |

: Effect of ASR noise (selected rows; `asr_noise.md`).

The classifier, trained on captions, loses only about 0.01 WindowDiff on ASR text and remains far ahead of
every baseline (best baseline on Whisper-tiny: 0.472). The unsupervised baselines are essentially
unaffected. Downstream, the "gold segments" rows isolate pure text noise: a retrieval proxy (find the
segment from its title) drops by 0.050 MRR with Whisper-tiny but only 0.016 with Whisper-large, so a
better ASR model recovers most of the loss. Per-video WER is barely correlated with ΔWindowDiff
(|ρ| ≤ 0.16).

## 5.5 User test

The planned task-based user test (navigator vs keyword search, task success, time and SUS) was
prepared: tasks, a logging page and a SUS sheet are in `plugin/usertest/` and `data/usertest/`. It was
not run with participants before the deadline, so we make no usability claims; the retrieval results
in §5.3 are the evidence for the system's usefulness.

# 6. Error analysis

The evaluation framework classifies each top-1 miss on the dev queries as a segmentation failure
(no segment can hit), a near miss (< 60 s), a lexical gap, an ASR error or a ranking error
(`outputs/results/error_analysis_dev.*`). For the best dev system in that run (learned segments +
BM25), **22 of the 50 dev queries are top-1 misses**:

| Cause | Misses | Share | Example |
|---|---|---|---|
| Ranking (a correct segment exists but ranks lower) | 7 | 32% | "How can a two-edge route be shorter than a direct edge…?" — top-1 is the neighbouring triangle-inequality passage 1:46 earlier |
| Lexical gap (query and answer share few words) | 5 | 23% | "…recover the actual sequence of stops taken?" — the lecture says "predecessor" and "path", never "stops" |
| ASR suspect (the answer's transcript is garbled) | 5 | 23% | a mis-transcribed sentence ("our chore this wrong term") hides the answer to a course-outcome question |
| Near miss (top-1 starts < 60 s from the answer) | 4 | 18% | "Why did it take about 30 years for the kernel idea to be appreciated?" — top-1 is 19 s early |
| No segment can hit (segmentation) | 1 | 5% | no segment starts within ±15 s of the answer; the nearest begins 19 s early |

: Causes of top-1 misses on OCW dev (learned + BM25).

Lexical gaps are the failure that dense retrieval and reranking target, and on the held-out test the
dense + rerank systems clearly beat keyword search (§5.3). Near misses would mostly count as hits under a looser
tolerance, consistent with the human start-time variation measured in §2.2. Only one miss is a pure
segmentation failure at the search operating point. Further patterns from the aggregate results:

* **Coverage, not ranking, limits coarse segmenters:** with TextTiling, 34.4% of test queries
  cannot be hit by any segment (ceiling 0.656), which is more than half of its 60.7% top-1 misses
  (TextTiling + hybrid). Fixed 71 s windows have almost no such failures (ceiling 0.992).
* **Under-segmentation of long monologues:** the 48-minute matrix-calculus lecture receives a single
  segment at threshold 0.9; at threshold 0.1 it receives 48.
* **Title failure modes:** copied creator conventions ("Intro", "MIT OpenCourseWare") and occasional
  hallucinated specifics on segments with little lexical content.

# 7. Ethics and limitations

* **Accent and speaker bias.** ASR accuracy varies by speaker; per-lecture WER ranges from 0.036 to
  0.158, worst on the two-speaker, notation-heavy lecture. No accent metadata is available, so we
  make no claims about accent.
* **Licensing.** Only CC BY-NC-SA lectures (audited) and CC BY-NC-SA YTSeg; non-commercial research
  use; no media are redistributed.
* **Auto-generated content.** Titles and boundaries are labelled "auto-generated" in the UI and can
  be wrong (§5.2).
* **Over-reliance.** The tool jumps to a moment but does not summarise, and is designed for review,
  not for skipping lectures.
* **Evaluation validity.** The team wrote the queries, which may bias wording toward the transcript;
  query types were balanced and a blind second annotation of 15 queries gave κ = 0.706. Test sets are small (122 queries), giving CIs
  of about ±0.09 on Hit@1.
* **Limited human evaluation.** The manual title rating and the user test were prepared but are not
  reported, so title quality and usability rest on automatic metrics and the retrieval benchmark.
* **Test-set use.** The YTSeg test split was scored more than once during development (each run is
  logged); the learned models were evaluated on it once, after validation tuning. Learned-segment
  retrieval has no OCW-test number (§5.3).

# 8. Deviations from the proposal

| Proposal | Delivered | Reason |
|---|---|---|
| 60 queries (20 dev / 40 test) | 172 queries (50 dev / 122 test) | narrower confidence intervals |
| Re-transcribe ~100 YTSeg videos with Whisper-base | YTSeg's released Whisper-tiny and Whisper-large transcripts (300 videos) | same question, no GPU transcription cost, two noise levels |
| Learned segments in the final retrieval test | Learned segments evaluated on dev only | the test queries were run once before the classifier was trained |
| One segmentation operating point | Chapter point (YTSeg val) and search point (OCW dev) | chapter-optimal boundaries are too coarse for ±15 s seeking |
| Player plugin, not a full browser extension | Player plugin plus a Chrome extension for YouTube and other sites | lets the system be used on any online lecture |
| Inter-annotator agreement | Done on 15 queries (κ = 0.706) | — |
| Manual title rating, user test | Prepared (sheets, tasks, scoring code) but not reported | not finished before the deadline |

# 9. Individual contributions

## Bijay Chhetri

**What I did and how.**

* **Boundary classifier (main segmentation model).** I framed topic segmentation as binary
  classification of every sentence gap: the input is the three sentences before and after the gap
  joined by `[SEP]`. I fine-tuned MiniLM-L12-H384 on YTSeg train. Boundaries are rare, so I
  subsampled negatives 1:5 and used a positive-class weight of 2. Training ran for 3 epochs (about
  1.5 h on a 12 GB laptop GPU), and gap F1 on validation rose from 0.600 to 0.619. I wrote the
  decoding step (`pick_boundaries`: threshold, minimum segment length and local-maximum window) and
  tuned it on YTSeg validation only (threshold 0.9, minimum length 3). On the test split it reaches
  WindowDiff 0.336 and boundary F1 0.389, against 0.479 and 0.106 for the best baseline.
* **Two operating points.** The chapter-optimal setting gave a retrieval ceiling of only 0.26 on the
  OCW dev queries. I wrote a dev-only sweep (`scripts/tune_learned_retrieval.py`, 36 settings) and
  found that a fine setting (threshold 0.1) gives the best dev MRR (0.655). The pipeline now computes
  the boundary probabilities once and uses them twice: coarse chapters for display and fine units for
  search.
* **Title generator.** I fine-tuned T5-small on YTSeg segment–title pairs with the prefix
  "generate title:". Validation loss fell from 2.386 to 2.296. On test it reaches ROUGE-L 0.392
  against 0.161 for TF-IDF, with a paired-bootstrap gain of +0.231.
* **Retrieval.** I implemented dense retrieval (Sentence-BERT all-MiniLM-L6-v2), cross-encoder
  reranking of the top 20 (ms-marco-MiniLM-L-6-v2) and a BM25 + dense hybrid with reciprocal-rank
  fusion. The sentence encoder is shared across per-lecture indexes to keep memory and start-up time
  low.
* **Backend and pipeline.** I built the end-to-end pipeline (ASR → sentences → segmentation →
  titles → index) and the FastAPI service (`/lectures`, `/segments`, `/search`, `/videos`), with
  the index warmed at start-up so the first query answers in about 50 ms.
* **Integration and evaluation runs.** I merged the team's work, added validation-only profiles to
  the evaluation runner, ran the YTSeg validation tuning and the single test run for the learned
  models (recorded in the test ledger), and plugged the trained models into the baseline index and
  the demo.
* **Beyond the proposal.** I wrote `scripts/add_video.py`, which adds any local recording to the
  demo in one command; on a 77-minute class recording it took about a minute. I also built a Chrome
  extension (Manifest V3, shadow-DOM panel, service-worker relay to the local API) that downloads a
  YouTube video's audio with yt-dlp, transcribes and indexes it in the background, and seeks the
  page's own video. On a 50-minute MIT lecture it was ready in 46 s.
* **Deliverables.** I wrote the methods and model-results sections and assembled the report, the
  slides and the recorded demo.

**Lessons learned.**

* **Tune for the task, not only the benchmark.** The setting that was best for segmentation metrics
  was close to useless for search. Segment coverage mattered more than segment quality, and only
  measuring on the downstream task exposed this.
* **Class imbalance needs explicit handling.** Boundaries are a small minority of sentence
  gaps, so negative subsampling, class weighting and a tuned decision threshold were essential;
  the default 0.5 threshold is not the right operating point.
* **Protect the test set.** Tuning only on validation and dev data, and logging every test run,
  kept our numbers honest. It also meant accepting a gap: learned-segment retrieval has no OCW test
  number because those queries had already been used once.
* **Small fine-tuned models go far.** A 33M-parameter MiniLM and a 60M-parameter T5-small beat
  every classical baseline, trained in hours on a laptop GPU, and run fast enough for interactive
  use.
* **Engineering details matter in practice.** Library upgrades (transformers 5), job time limits on
  long training runs, browser CORS rules and video formats each cost time. Reproducible scripts and
  cached intermediate results made recovery quick.
* **Plan human evaluation early.** The agreement check, manual title rating and user study were
  prepared but not completed. Next time they should be scheduled in the first half of the project,
  not at the end.

## Abhishek Thadem

**What he did and how.**

* **YTSeg data pipeline and EDA.** He wrote the loader and preprocessing for YTSeg
  (`data/ytseg.py`): it converts creator chapters into binary sentence-boundary labels from the
  `[CSTART] title [CEND]` markers, checks them against the released binary targets (100% agreement)
  and builds 149,365 / 13,371 / 13,296 segment–title pairs for train / val / test. His EDA
  (`data/eda.py`) produced the dataset statistics in §2.1. It found the 4.2% boundary rate that drove
  our class-imbalance handling, and the train-split priors (11 sentences / 71 s, minimum segment
  length 4) used by the baselines.
* **MIT OCW evaluation set.** YTSeg has no search queries, so he built a new retrieval benchmark
  (`data/eval_set.py`). He selected eight MIT OCW lectures (7.9 hours, ten lecturers, four computer
  science and four mathematics/statistics) and audited every licence. He transcribed the audio with
  faster-whisper `small` with word timestamps and measured WER against the official transcripts
  (0.036–0.158). He wrote 172 natural-language queries with time-range answers, about three times
  the 60 in the proposal, typed as lexical, paraphrase or conceptual. He split them into 50 dev and
  122 test, stratified by lecture and frozen before any system was run. He also prepared the blind
  peer-annotation sheet with neutral transcript copies.
* **ASR utilities.** He wrote the Whisper wrapper, the sentence splitter that keeps word timestamps,
  WER scoring and the noise utilities (`asr/`).
* **Baselines.** He implemented every baseline the learned models are compared against:
  * segmentation: fixed windows, TextTiling and Sentence-BERT embedding dips
    (`segmentation/baselines/`), with hyper-parameters tuned on YTSeg validation;
  * titles: TF-IDF keyword titles (IDF fit on YTSeg train);
  * retrieval: BM25 and the transcript keyword search that stands for what students do today.
* **Evaluation framework.** He wrote the metric code (`evaluation/`), unit-tested against `segeval`:
  * segmentation: Pk, WindowDiff and strict and tolerant boundary F1;
  * titles: ROUGE-L and BERTScore;
  * retrieval: Hit@k, MRR and the ceiling under the ±15 s rule.
  
  He added bootstrap confidence intervals, paired bootstrap tests with Holm correction, and
  inter-annotator agreement (κ and span overlap). He built a test ledger that logs every test-set
  evaluation, and table generators that write the Markdown and LaTeX result tables.
* **Experiment runner.** He wrote `scripts/run.py`, a single config-driven runner (`configs/eval.yaml`
  with named profiles). It reproduces every stage from data preparation to the collected result
  tables. He also wrote the Makefile targets and continuous integration (lint and tests).
* **Experiments.**
  * ASR noise: he ran the study on 300 paired YTSeg test videos, comparing captions with
    Whisper-tiny and Whisper-large transcripts.
  * Retrieval test: he ran the single held-out OCW test, where 71-second windows with dense
    retrieval and reranking reach Hit@1 0.648 and MRR 0.737, against 0.459 and 0.576 for keyword
    search.
  * Error analysis: he set up the error-analysis tooling that sorts retrieval misses by cause.
* **Player plugin and user-test tooling.** He built the JavaScript player widget
  (`plugin/lecture-navigator.js`): search box, ranked results, chapter list, timeline ticks and seek.
  It supports HTML5 and YouTube players. He also wrote the one-port server that serves the page and
  the API together (`scripts/serve_plugin.py`). For the user study he built a test mode that logs
  task success and time per condition, plus a SUS questionnaire.
* **Report.** He wrote the data, baselines, evaluation-protocol and ASR-noise sections.

# References

* Beeferman, D., Berger, A., & Lafferty, J. (1999). Statistical models for text segmentation. *Machine Learning*, 34(1–3), 177–210.
* Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL-HLT*, 4171–4186.
* Hearst, M. A. (1997). TextTiling: Segmenting text into multi-paragraph subtopic passages. *Computational Linguistics*, 23(1), 33–64.
* Lin, C.-Y. (2004). ROUGE: A package for automatic evaluation of summaries. *Text Summarization Branches Out*, 74–81.
* Massachusetts Institute of Technology. (n.d.). *MIT OpenCourseWare*. https://ocw.mit.edu/
* Pevzner, L., & Hearst, M. A. (2002). A critique and improvement of an evaluation metric for text segmentation. *Computational Linguistics*, 28(1), 19–36.
* Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2023). Robust speech recognition via large-scale weak supervision. *ICML*, PMLR 202, 28492–28518.
* Raffel, C., et al. (2020). Exploring the limits of transfer learning with a unified text-to-text transformer. *JMLR*, 21(140), 1–67.
* Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP-IJCNLP*, 3982–3992.
* Retkowski, F., & Waibel, A. (2024). From text segmentation to smart chaptering: A novel benchmark for structuring video transcriptions. *EACL*, 406–419.
* Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in IR*, 3(4), 333–389.
* Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers. *NeurIPS*.
* Zhang, T., Kishore, V., Wu, F., Weinberger, K. Q., & Artzi, Y. (2020). BERTScore: Evaluating text generation with BERT. *ICLR*.
