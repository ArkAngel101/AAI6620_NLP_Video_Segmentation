# How to test Lecture Navigator

Five layers, cheapest first. Layers 1–4 need **no internet and no GPU** and use synthetic data
or tiny random models, so they prove the code *runs* — not that the models are *good*. Layer 5
is the first run on real data.

| Layer | Command | Time | Needs | What it proves |
|---|---|---|---|---|
| 1. Lint + types | `make lint` · `mypy src scripts` | 10 s | dev extras | no undefined names, unused imports, type mismatches |
| 2. Unit + integration tests | `make test` | ~15 s | `[dev]`; torch for the model tests | every metric, loader, baseline, CLI helper; **real** training/inference code on tiny models |
| 3. Plugin unit tests | `make test-js` | 1 s | Node ≥ 18 | time formatting, YouTube URLs, find baseline, API client (payload, errors, aborting old queries) |
| 4a. Pipeline smoke | `make smoke` | 30 s | `[dev]` | every experiment script end to end on synthetic YTSeg + OCW data |
| 4b. Smoke with models | `make smoke-models` | ~1 min | torch | Bijay's `train_boundary` / `train_title`, learned segmenter, T5 titles, dense / rerank / hybrid, `build_index`, all evaluation runners |
| 4c. Browser end to end | `make test-e2e` | 15 s | playwright, Chrome, ffmpeg | API + plugin in Chrome: search → result list → `<video>` seeks into the ±15 s window; user-test log download |
| 5. Real data (Colab) | checklist below | 1–3 h | GPU, HF access | the code works on the real YTSeg schema, real Whisper, real checkpoints |

`make check` runs layers 1, 2, 3 and 4a. CI (`.github/workflows/ci.yml`) runs them on every push.

## What the tests cover

- **Metrics are checked against reference libraries**: Pk and WindowDiff against `segeval`
  (40 random segmentations, exact match), WER against `jiwer`, Cohen's kappa against
  scikit-learn, ROUGE-L fallback against `rouge-score`.
- **Hand-over contracts**: processed YTSeg rows satisfy Bijay's `BoundaryDataset` assumptions
  (`len(sentences) == len(labels)`, `labels[0] == 1`, one label per chapter); BM25 works inside
  Bijay's `HybridRetriever`; `LearnedSegmenter` wraps `BoundaryPredictor`.
- **Proposal rules**: the ±15 s hit rule reproduces Fig. 3 exactly (305 s and 378 s hit, 450 s
  misses for answer 312–368 s); tuning refuses the test split; the query split refuses to re-split.
- **Model code paths** (`tests/test_models_integration.py`): tiny BERT / T5 / SBERT /
  cross-encoder built offline by `lecture_navigator.testing.build_tiny_models`.
- **Whisper flow** (`tests/test_transcribe_and_loaders.py`): fake faster-whisper backend →
  sentences, caching (same model reused, different model re-transcribes), licence gate in the CLI.

## Layer 5: first real run (Colab, in this order)

Each step is cheap and catches a different class of problem before you spend GPU hours.

```bash
!git clone <repo> && cd AAI6620_NLP_Video_Segmentation && bash scripts/colab_setup.sh
!make test                                         # same tests as locally, now on Colab's library versions

# 1. Real YTSeg schema: 50 videos first
# in configs/eval.yaml: run: [prepare], data.max_videos: 50, paths.processed: data/processed_try
!python scripts/run.py --config configs/eval.yaml
!head -c 600 data/processed_try/ytseg_train.jsonl  # sentences look like sentences? labels start with 1?
!python -c "import json; m=json.load(open('data/processed_try/manifest.json')); print(m['splits'][0]['variants']['ref']['label_sources'], m['splits'][0]['variants']['ref']['convention'])"
#    expect label_sources == {'markers': ~50} and marker agreement ~1.0 for one convention.
#    If label_sources says binary:* and agreement is missing, open one raw record and pass
#    --label-convention start|end explicitly.

# 2. Full preprocessing + EDA
# run: [prepare, eda]   (sanity: ~19k videos, boundary rate a few %, segment length tens of sentences)
!python scripts/run.py --config configs/eval.yaml

# 3. Whisper on ONE lecture, then listen-check 3 random timestamps against the transcript
# run: [transcribe], transcribe.only: [<lecture_id>]
!python scripts/run.py --config configs/eval.yaml

# 4. Baselines on a slice of val before the full runs
# run: [segmentation], segmentation.splits: {val: 100}
!python scripts/run.py --config configs/eval.yaml
#    sanity: texttiling/embedding should beat fixed on WindowDiff; if not, check EDA-derived params

# 5. Retrieval on dev queries (once queries exist)
# run: [retrieval], retrieval.split: dev
!python scripts/run.py --config configs/eval.yaml
#    sanity: 'ceiling' should be high (> 0.8) for every segmenter; keyword baseline non-zero
```

Red flags worth stopping for: Pk/WindowDiff near 0.5 for everything (labels misaligned);
ceiling < 0.5 (segments far too long, or answer ranges mis-typed in m:ss); keyword baseline at 0
(queries never share words with transcripts — check the transcript language/normalisation);
WER above ~0.4 on YTSeg `wl` (wrong variant field).

## Adding a test

Pure logic → a unit test next to the existing ones, using `tests/conftest.py` fixtures
(`lecture`, `raw_videos`, `encoder`). Anything touching models → `tests/test_models_integration.py`
with the `tiny` fixture. Never download a model inside a test.
