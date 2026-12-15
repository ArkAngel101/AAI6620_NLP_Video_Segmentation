# Report sections owned by Bijay

Numbers come from `docs/report/results_tables.md`, `outputs/results/*` and the training logs.
`[…]` = fill in after the corresponding run.

---

## Methods: boundary classifier

**Task framing.** Topic segmentation is cast as binary classification of every *gap* between two
consecutive sentences: does sentence *i* open a new chapter? Each example is the text of the
`left_context = 3` sentences before the gap and `right_context = 3` sentences after it, joined by the
encoder's `[SEP]` token and truncated to 256 word pieces (`segmentation/dataset.py`, `gaps.py`).

**Model.** `microsoft/MiniLM-L12-H384-uncased` (33M parameters) with a 2-way sequence-classification
head (`segmentation/model.py`). MiniLM was chosen over BERT-base for speed (proposal Risk 1 and the
sub-second search target); inference over a 1-hour lecture (~1,000 gaps) takes seconds on a GPU.

**Class imbalance.** Only 4.16% of gaps in YTSeg train are chapter boundaries (EDA table). We
(i) subsample negatives to 5 per positive in each training video and (ii) weight the positive class
by 2.0 in the cross-entropy loss (`WeightedTrainer`).

**Training.** YTSeg train split (16,403 videos, ~781k gap examples after subsampling), 3 epochs,
batch 32, AdamW, lr 5e-5, weight decay 0.01, 6% linear warm-up, fp16, seed 42, one RTX 5070 Ti
(~1.5 h). The checkpoint with the best gap-level F1 on a 1:5-subsampled val set is kept
(epoch 3: precision 0.592, recall 0.649, F1 0.619; epochs 1–2: F1 0.600 / 0.618).

**Decoding.** Gap probabilities are turned into boundaries by `pick_boundaries`: keep a gap if
p ≥ threshold, it is the local maximum within ±5 sentences, and it is at least `min_len` sentences
after the previous boundary.

**Validation tuning (val split only).** Threshold ∈ {0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95} ×
min_len ∈ {3, 5, 8} on 300 full val videos, selected by WindowDiff (the protocol metric). The grid
was first {0.3–0.7} × {3, 5, 8, 10}; its optimum sat on the 0.7 edge, so it was widened. Selected:
**threshold 0.9, min_len 3**. The high threshold is expected: training on 1:5 subsampled negatives
with a positive-class weight shifts the model's probabilities upward relative to the true 4% rate.

| Learned segmenter, YTSeg val (300 videos) | threshold 0.7 | 0.85 | **0.9** | 0.95 |
|---|---|---|---|---|
| WindowDiff (min_len 3) | 0.397 | 0.351 | **0.348** | 0.362 |
| strict F1 (min_len 3) | 0.364 | 0.386 | 0.371 | 0.312 |

Val comparison with the tuned baselines (95% bootstrap CIs, `segmentation_val.md`):

| system | F1 | Pk ↓ | WindowDiff ↓ | segs/doc |
|---|---|---|---|---|
| fixed | 0.052 | 0.541 | 0.635 | 20.4 |
| TextTiling | 0.081 | 0.449 | 0.490 | 10.2 |
| embedding dips | 0.103 | 0.441 | 0.488 | 10.2 |
| **learned (ours)** | **0.371 [0.335, 0.409]** | **0.331 [0.315, 0.347]** | **0.348 [0.330, 0.366]** | 5.9 |
| reference | – | – | – | 9.3 |

**Observation.** At the WindowDiff-optimal threshold the model under-segments (5.9 vs 9.3 segments
per video); a lower threshold (0.85) gives slightly higher strict F1. Longer segments matter
downstream: the retrieval encoders truncate long inputs (MiniLM 256 / cross-encoder 512 tokens).

## Methods: title generator

**Model.** `t5-small` (60M) fine-tuned as text-to-text: input `"generate title: " + segment text`
(truncated to 512 tokens), target = the creator-written chapter title (≤ 32 tokens; YTSeg titles
have a median of 3 words).

**Training.** 149,365 segment–title pairs from YTSeg train, validation on 13,371 val pairs,
3 epochs, batch 16, lr 3e-4, weight decay 0.01, 5% warm-up, fp32 (T5 is unstable in fp16),
seed 42, best checkpoint by val loss (epochs 1/2/3: 2.386 / 2.311 / **2.296**; ~1.7 h on one
RTX 5070 Ti). Decoding: beam search (4 beams), ≤ 24 new tokens.

**Results (val, 2,000 sampled pairs, `titles_val.md`).**

| system | ROUGE-L | BERTScore F1 (rescaled) | words |
|---|---|---|---|
| TF-IDF keywords | 0.156 [0.148, 0.164] | 0.119 [0.112, 0.127] | 4.2 |
| **T5-small (ours)** | **0.382 [0.365, 0.399]** | **0.450 [0.435, 0.464]** | 4.0 |
| creator titles | – | – | 3.8 |

Paired bootstrap, T5 − TF-IDF ROUGE-L: +0.226 [0.209, 0.243], p < 0.001 (T5 better on 1,089
titles, worse on 360, tied on 551). Qualitatively T5 produces short headline-style titles
("Bulk quantities", "Collar Jewelry", "Colors in user interface design") where TF-IDF lists
keywords ("Aldi, Onions, Bulk"); it also copies generic creator conventions ("Intro").

## Results: segmentation and titles (YTSeg test, evaluated once with the final models)

Run once after validation tuning (`--profile models_test`, logged in `test_ledger.jsonl`); the
baselines' test numbers are identical to the earlier baseline-only runs.

**Segmentation** (all 1,448 test videos, `segmentation_test.md`, 95% CIs):

| system | F1 | F1 ±2 | Pk ↓ | WindowDiff ↓ | segs/doc |
|---|---|---|---|---|---|
| fixed | 0.056 | 0.266 | 0.525 | 0.605 | 18.7 |
| TextTiling | 0.084 | 0.288 | 0.446 | 0.485 | 9.3 |
| embedding dips | 0.106 | 0.297 | 0.438 | 0.479 | 9.3 |
| **learned (ours)** | **0.389 [0.371, 0.407]** | **0.477** | **0.320 [0.312, 0.327]** | **0.336 [0.328, 0.343]** | 5.9 |
| reference | – | – | – | – | 9.2 |

The fine-tuned classifier lowers WindowDiff by 0.143 absolute (−30% relative) and Pk by 0.118 versus
the best baseline and has 3.7× its strict F1; all intervals are disjoint. Test matches val closely
(WD 0.336 vs 0.348), so the val tuning did not over-fit.

**Titles** (2,000 sampled test pairs, `titles_test.md`):

| system | ROUGE-L | BERTScore F1 (rescaled) | words |
|---|---|---|---|
| TF-IDF keywords | 0.161 [0.152, 0.169] | 0.117 [0.110, 0.125] | 4.2 |
| **T5-small (ours)** | **0.392 [0.374, 0.409]** | **0.448 [0.434, 0.463]** | 4.2 |
| creator titles | – | – | 3.9 |

Paired bootstrap, T5 − TF-IDF ROUGE-L: +0.231 [0.214, 0.248], p < 0.001 (better on 1,124, worse on
348, tied on 528).

**ASR noise** (300 paired test videos, `asr_noise.md`). With Whisper-tiny transcripts (WER 0.144)
the learned segmenter's WindowDiff rises slightly, 0.335 → 0.346 (Δ +0.011 [+0.000, +0.022]); with
Whisper-large (WER 0.075) Δ +0.010 [+0.001, +0.019]. It remains far ahead of every baseline on ASR
text (best baseline on Whisper-tiny: 0.472), i.e. the classifier was trained on captions but
transfers to ASR transcripts with a small, borderline-significant loss.

## Retrieval with learned segments (OCW dev)

**Two operating points.** With the YTSeg-val (WindowDiff) setting, threshold 0.9, the classifier
returns ~7 chapters per OCW lecture (5–10 min each; one lecture gets a single segment). The ±15 s
rule needs a segment to *start* near the answer, so only 26% of dev queries can be hit by any
segment (oracle ceiling 0.26) and learned + dense_rerank reaches MRR 0.197. The proposal allows
retrieval parameters to be tuned on the dev queries, so we swept threshold × min_len ×
local_window for search (`scripts/tune_learned_retrieval.py`, `learned_retrieval_tuning_dev.md`):

| threshold (min_len 3, lw 2) | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|---|
| segments / lecture | 80.8 | 64.6 | 53.8 | 41.1 | 26.4 | 7.1 |
| oracle ceiling | 0.98 | 0.98 | 0.94 | 0.88 | 0.74 | 0.26 |
| dense_rerank MRR | **0.655** | 0.639 | 0.600 | 0.534 | 0.452 | 0.197 |

Selected for search: threshold 0.1, min_len 3, local_window 2 (~40 s segments). It sits at the edge
of the grid; we did not push lower, to avoid over-fitting 50 dev queries.

**Dev results** (`retrieval_dev.md`, n = 50, 95% CIs):

| system | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| keyword (raw transcript) | 0.44 | 0.60 | 0.68 | 0.538 [0.417, 0.657] |
| fixed 71 s + dense_rerank | 0.50 | 0.66 | 0.74 | 0.606 [0.490, 0.723] |
| **learned + dense_rerank** | **0.56** | **0.76** | 0.78 | **0.655 [0.544, 0.771]** |
| learned + bm25 | 0.56 | 0.72 | 0.78 | 0.657 [0.545, 0.773] |

Learned boundaries beat equal-purpose fixed windows on every cut-off, but with 50 queries the
intervals overlap and the gain over keyword search is not significant after Holm correction.

**Interpretation.** One classifier serves two purposes at different thresholds: coarse, titled
chapters for display (0.9) and fine, topic-aligned units for seeking (0.1). Fine learned units still
outperform fixed windows of similar granularity because their starts fall at topical shifts.

**Test caveat.** The 122 OCW test queries were evaluated once, before the learned checkpoint
existed; learned-segment retrieval is therefore reported on dev only.

## System and demo

FastAPI backend (`api/main.py`): `POST /lectures` segments, titles and indexes a transcript;
`POST /search` returns ranked segments with start times (`dense_rerank` by default: Sentence-BERT
`all-MiniLM-L6-v2` recall of 20 candidates, then `cross-encoder/ms-marco-MiniLM-L-6-v2` rerank).
One encoder instance is shared by all per-lecture indexes, and the default index is built at
start-up. Median search latency on the dev queries: ~39 ms for learned + dense_rerank, 2 ms for dense
only, < 1 ms for BM25 (`retrieval_dev.md`), well inside the sub-second target. The demo index
(`baseline_index` in `eval.yaml`) uses the learned segmenter at the search operating point and T5 titles.

## Inter-annotator agreement

[Cohen's κ and span overlap on the 15 peer queries, from the `agreement` profile]
