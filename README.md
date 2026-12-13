# Lecture Navigator: Topic Segmentation & Semantic Search for Lecture Video

AAI6620 Applied NLP, Group 9 (Abhishek Thadem, Bijay Chhetri). Prof. Mitch Harris.
Full proposal: [`docs/proposal.pdf`](docs/proposal.pdf).

Pipeline: Whisper ASR → sentence splitting → **boundary classifier** (segmentation) →
**T5-small title generation** → segment index → **retrieval** (BM25 / dense / dense + cross-encoder rerank / hybrid) → FastAPI → JS player plugin.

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
| Experiment runners, eval config | `scripts/{prepare_ytseg,eda_ytseg,eval_set,transcribe,evaluate_*,asr_noise,error_analysis,collect_results}.py`, `configs/eval.yaml` | Abhishek |
| JavaScript plugin + user test | `plugin/`, `scripts/{serve_plugin,build_baseline_index,analyze_user_test}.py` | Abhishek |

Testing strategy and the first-real-run checklist: [`docs/TESTING.md`](docs/TESTING.md).
Hand-over formats and the REST API: [`docs/interfaces.md`](docs/interfaces.md). Shared dataclasses:
`src/lecture_navigator/schemas.py` (change by agreement only). Notes on shared code:
[`docs/review_notes_for_bijay.md`](docs/review_notes_for_bijay.md).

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

```bash
# Week 11 — data
python scripts/prepare_ytseg.py --source hf                                  # -> data/processed/ (hand to Bijay)
python scripts/prepare_ytseg.py --source hf --splits test --variants ref wt wl   # ASR variants
python scripts/eda_ytseg.py                                                  # -> outputs/eda/

# Weeks 11–12 — evaluation set (see docs/eval_set_guide.md; this part is manual)
python scripts/eval_set.py init && $EDITOR data/eval/lectures.yaml
python scripts/eval_set.py check-licenses
python scripts/transcribe.py --model small                                   # GPU recommended
python scripts/eval_set.py import-queries data/eval/queries.csv
python scripts/eval_set.py validate && python scripts/eval_set.py split
python scripts/eval_set.py peer-sheet      # ... classmate annotates ...
python scripts/eval_set.py agreement data/eval/peer/peer_answers.csv

# Weeks 12–14 — baselines + evaluation (tune on val/dev, then test ONCE)
make seg-tune seg-test titles retrieval-dev        # then: make retrieval-test
make asr-noise                                     # optional GPU extra: scripts/asr_noise.py retranscribe --model base
python scripts/asr_noise.py ocw                    # needs reference_transcript per lecture

# Week 14 — plugin + user test (plugin/USER_TEST.md)
python scripts/build_baseline_index.py data/eval/transcripts/*.json   # or Bijay's build_index.py
python scripts/serve.py &  python scripts/serve_plugin.py             # open http://localhost:8080/plugin/
python scripts/analyze_user_test.py data/usertest/*.json --sus data/usertest/sus.csv

# Week 15 — error analysis + report
python scripts/error_analysis.py --split test
python scripts/collect_results.py                  # -> docs/report/results_tables.md
```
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
  `--tune` refuses to run on test; the query split refuses to be regenerated.
- Every test-split evaluation is appended to `outputs/results/test_ledger.jsonl`.
- All metrics carry 95% bootstrap CIs; system comparisons use paired bootstrap + Holm correction.
- Pk/WindowDiff are unit-tested against `segeval`, WER against `jiwer`, kappa against scikit-learn.
- Retrieval tables include a `ceiling` column: the share of queries for which *any* segment start is
  within ±15 s of the answer, which shows how much of a ranking difference is really a segmentation difference.

## Layout

```
configs/      boundary.yaml title.yaml pipeline.yaml (Bijay) · eval.yaml (Abhishek)
scripts/      train_*, build_index, serve (Bijay) · prepare_ytseg, eda_ytseg, eval_set, transcribe,
              evaluate_{segmentation,retrieval,titles}, asr_noise, error_analysis, collect_results,
              build_baseline_index, serve_plugin, analyze_user_test, make_smoke_data (Abhishek)
src/lecture_navigator/
  schemas.py pipeline.py api/ segmentation/{model,dataset,train,predict}.py titling/{train,generate}.py
  retrieval/{base,dense,reranker,hybrid}.py                                        (Bijay)
  data/ asr/ evaluation/ segmentation/baselines/ retrieval/bm25.py titling/{tfidf,base}.py
  utils/{io,text,cli,compat}.py testing.py                                         (Abhishek)
plugin/       lecture-navigator.{js,css}, index.html, USER_TEST.md (Abhishek)
docs/         interfaces.md, eval_set_guide.md, review_notes_for_bijay.md, report/
data/         raw/ processed/ eval/ cache/   (git-ignored)
tests/        unit tests + synthetic fixtures
```
