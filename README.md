# Lecture Navigator: Topic Segmentation & Semantic Search for Lecture Video

AAI6620 Applied NLP, Group 9 (Abhishek Thadem, Bijay Chhetri). Prof. Mitch Harris.
Full proposal: [`docs/proposal.pdf`](docs/proposal.pdf).

Pipeline: Whisper ASR → sentence splitting → **boundary classifier** (segmentation) →
**T5-small title generation** → segment index → **retrieval** (BM25 / dense / dense + cross-encoder rerank / hybrid) → FastAPI → JS player plugin.

## Ownership

| Area | Path | Owner |
|---|---|---|
| Boundary classifier (MiniLM/BERT fine-tune) | `src/lecture_navigator/segmentation/` | **Bijay** |
| Title generator (T5-small) | `src/lecture_navigator/titling/` | **Bijay** |
| Dense retrieval, cross-encoder reranker, hybrid (RRF) | `src/lecture_navigator/retrieval/{dense,reranker,hybrid}.py` | **Bijay** |
| FastAPI backend + end-to-end pipeline | `src/lecture_navigator/{api,pipeline.py}` | **Bijay** |
| Compute setup, training scripts, configs, tracking | `scripts/`, `configs/` | **Bijay** |
| YTSeg preprocessing, MIT OCW eval set, queries | `src/lecture_navigator/data/`, `data/` | Abhishek |
| ASR (Whisper), ASR-noise experiment | `src/lecture_navigator/asr/` | Abhishek |
| Baselines (fixed window, TextTiling, embedding dips, BM25, TF-IDF titles) | `segmentation/baselines/`, `retrieval/bm25.py` | Abhishek |
| Evaluation framework (F1/Pk/WD, ROUGE/BERTScore, Recall/MRR, bootstrap CI) | `src/lecture_navigator/evaluation/` | Abhishek |
| JavaScript plugin + user test | `plugin/` | Abhishek |

Hand-over formats and the REST API are specified in [`docs/interfaces.md`](docs/interfaces.md).
Shared dataclasses live in `src/lecture_navigator/schemas.py`; change them by agreement only.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # core + tests
pip install -e ".[asr,eval,tracking]"   # as needed
pytest
```

On a free Colab T4: `bash scripts/colab_setup.sh`.

## Bijay's workflow

```bash
# 1. wait for Abhishek's data/processed/*.jsonl (weeks 11-12), then:
python scripts/train_boundary.py --config configs/boundary.yaml
python scripts/train_title.py    --config configs/title.yaml

# 2. segment + title + index lectures, then serve
python scripts/build_index.py data/eval/transcripts/*.json --out outputs/index.json
python scripts/serve.py
curl -X POST localhost:8000/search -H 'content-type: application/json' \
     -d '{"query": "how does gradient descent update weights", "lecture_id": "6.034-lec3"}'
```

Rules from the proposal: tune hyperparameters on the **validation** split / 20 dev queries only;
the test split and 40 test queries are evaluated once. Whisper transcripts are cached.

## Layout

```
configs/      boundary.yaml, title.yaml, pipeline.yaml
scripts/      train_*, build_index, serve, colab_setup
src/lecture_navigator/
  schemas.py  segmentation/  titling/  retrieval/  pipeline.py  api/     (Bijay)
  data/  asr/  evaluation/  segmentation/baselines/  retrieval/bm25.py   (Abhishek, stubs)
plugin/       demo page (Abhishek)
data/         raw/ processed/ eval/   (git-ignored)
tests/
```

## Timeline (weeks 11–15)

11 setup/baselines · 12 queries + start boundary fine-tune · 13 finish classifier, T5 titles, retrieval on dev ·
14 FastAPI + plugin, ASR-noise & segmentation→retrieval ablation · 15 error analysis, report, demo.
