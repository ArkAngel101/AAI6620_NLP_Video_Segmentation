# Lecture Navigator: Topic Segmentation & Semantic Search for Lecture Video

AAI6620 Applied NLP, Group 9 (Abhishek Thadem, Bijay Chhetri). Prof. Mitch Harris.
Full proposal: [`docs/proposal.pdf`](docs/proposal.pdf).

Pipeline: Whisper ASR → sentence splitting → **boundary classifier** (segmentation) →
**T5-small title generation** → segment index → **retrieval** (BM25 / dense / dense + cross-encoder rerank / hybrid) → FastAPI → JS player plugin.

## Final deliverables

| Deliverable | File |
|---|---|
| Final report | [`docs/report/Group_9_AAI6620_FinalProject.pdf`](docs/report/Group_9_AAI6620_FinalProject.pdf) and `.docx` (source: `final_report.md`, build: `docs/report/build_report.py`) |
| Presentation | [`docs/report/final_presentation.pptx`](docs/report/final_presentation.pptx) |
| Demo video | [`docs/report/demo.mp4`](docs/report/demo.mp4) |
| All result tables | [`docs/report/results_tables.md`](docs/report/results_tables.md) |

Headline results: segmentation WindowDiff **0.336** vs 0.479 for the best baseline (YTSeg test);
T5 titles ROUGE-L **0.392** vs 0.161 for TF-IDF; on OCW test queries dense + rerank Hit@1 **0.648**
vs 0.459 for keyword search.

Reproduce the demo: `bash scripts/colab_setup.sh` or the setup below, put the trained checkpoints in
`outputs/boundary/best` and `outputs/title/best`, download the lecture videos
(`download_url` in `data/eval/lectures.yaml`) to `data/eval/media/<lecture_id>.mp4`, build the
indexes with `python scripts/run.py --config configs/eval.yaml --profile dev`, then `make serve-plugin`.

## Ownership

| Area | Path | Owner |
|---|---|---|
| Boundary classifier (MiniLM/BERT fine-tune) | `src/lecture_navigator/segmentation/{model,dataset,train,predict}.py` | Bijay |
| Title generator (T5-small) | `src/lecture_navigator/titling/{train,generate}.py` | Bijay |
| Dense retrieval, cross-encoder reranker, hybrid (RRF) | `src/lecture_navigator/retrieval/{dense,reranker,hybrid}.py` | Bijay |
| FastAPI backend + end-to-end pipeline | `src/lecture_navigator/{api,pipeline.py}` | Bijay |
| Training scripts, model configs | `scripts/train_*`, `scripts/{build_index,serve}.py`, `configs/{boundary,title,pipeline}.yaml` | Bijay |
| YTSeg preprocessing, labels, windowing, EDA | `src/lecture_navigator/data/{ytseg,eda}.py` | Abhishek |
| MIT OCW eval set: manifest, licence audit, queries, split, κ | `src/lecture_navigator/data/eval_set.py`, `docs/eval_set_guide.md` | Abhishek |
| Whisper ASR, sentence splitting, WER, ASR-noise experiment | `src/lecture_navigator/asr/` | Abhishek |
| Segmentation baselines (fixed, TextTiling, embedding dips) + learned-model adapter | `src/lecture_navigator/segmentation/baselines/` | Abhishek |
| BM25 + raw-transcript keyword search, TF-IDF titles | `retrieval/bm25.py`, `titling/tfidf.py` | Abhishek |
| Evaluation framework (F1/Pk/WD, ROUGE/BERTScore, Hit@k/MRR, bootstrap, paired tests, κ, tables) | `src/lecture_navigator/evaluation/` | Abhishek |
| Experiment runners, eval config | `scripts/run.py`, `configs/eval.yaml` | Abhishek |
| JavaScript plugin + user test | `plugin/`, `scripts/serve_plugin.py` | Abhishek |

Testing strategy and the first-real-run checklist: [`docs/TESTING.md`](docs/TESTING.md).
Hand-over formats and the REST API: [`docs/interfaces.md`](docs/interfaces.md). Shared dataclasses:
`src/lecture_navigator/schemas.py` (change by agreement only).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                 # core + tests
pip install -e ".[asr,eval,tracking]"   # Whisper, BERTScore/plots, W&B — as needed
make check                              # lint + tests + plugin tests + synthetic pipeline (~1 min, offline)
make smoke-models                       # + Bijay's training and every model path on tiny offline models
```
On a free Colab T4: `bash scripts/colab_setup.sh`.

## Abhishek's workflow (proposal §7)

Everything runs from one config and one command. Change **only** `configs/eval.yaml`:
list the stages under `run:` and set each stage's section, then

```bash
python scripts/run.py --config configs/eval.yaml       # or: make run
```

| Week | `run:` stages | what to set in `configs/eval.yaml` |
|---|---|---|
| 11 | `prepare`, `eda` | `data.splits` (incl. `test: [ref, wt, wl]`), `data.source` |
| 11–12 | `eval_set`, `transcribe` | `eval_set.steps` (`init`, `check-licenses`, `import-queries`, `validate`, `split`, `peer-sheet`, `agreement`, `context`), `transcribe.whisper` — manual parts: docs/eval_set_guide.md |
| 12–14 | `segmentation`, `titles`, `retrieval`, `asr_noise` | `segmentation.tune_split`/`splits`, `titles.splits`/`bertscore`, `retrieval.split` (dev, then test once), `asr_noise.tasks` |
| 14 | `baseline_index`, `user_test` | `baseline_index`, `paths.user_logs`; serve: `make serve-plugin` (page + search API on one port) |
| 15 | `error_analysis`, `collect` | `error_analysis.split` → `paths.report_tables` |

When Bijay's checkpoints exist in `outputs/boundary/best` and `outputs/title/best`, the
`learned` segmenter and `t5` titles are picked up automatically by every runner; until then they
are skipped with a warning, so the baselines can be finished first.

## Bijay's workflow

```bash
python scripts/train_boundary.py --config configs/boundary.yaml
python scripts/train_title.py    --config configs/title.yaml
python scripts/build_index.py data/eval/transcripts/*.json --out outputs/index.json
python scripts/serve.py
curl -X POST localhost:8000/search -H 'content-type: application/json' \
     -d '{"query": "how does gradient descent update weights", "lecture_id": "6.034-lec3"}'
```

## Methodological guard-rails built into the code

- Baseline hyper-parameters come from the **train** split (EDA) or a small grid on **val**;
  tuning refuses the test split; the query split refuses to be regenerated.
- Every test-split evaluation is appended to `outputs/results/test_ledger.jsonl`.
- All metrics carry 95% bootstrap CIs; system comparisons use paired bootstrap + Holm correction.
- Pk/WindowDiff are unit-tested against `segeval`, WER against `jiwer`, kappa against scikit-learn.
- Retrieval tables include a `ceiling` column: the share of queries for which *any* segment start is
  within ±15 s of the answer, which shows how much of a ranking difference is really a segmentation difference.

## Layout

```
configs/      boundary.yaml title.yaml pipeline.yaml (Bijay) · eval.yaml (Abhishek)
scripts/      train_*, build_index, serve (Bijay) · run (every experiment stage), serve_plugin,
              make_smoke_data (Abhishek)
src/lecture_navigator/
  schemas.py pipeline.py api/ segmentation/{model,dataset,train,predict}.py titling/{train,generate}.py
  retrieval/{base,dense,reranker,hybrid}.py                                        (Bijay)
  data/ asr/ evaluation/ segmentation/baselines/ retrieval/bm25.py titling/{tfidf,base}.py
  utils/{io,text,cli,compat}.py testing.py                                         (Abhishek)
plugin/       lecture-navigator.{js,css}, index.html, USER_TEST.md (Abhishek)
docs/         interfaces.md, eval_set_guide.md, report/
data/         raw/ processed/ eval/ cache/   (git-ignored)
tests/        unit tests + synthetic fixtures
```
