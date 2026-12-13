# Lecture Navigator — common workflows. `make help` lists targets.
PY ?= python
CFG ?= configs/eval.yaml

help:  ## list targets
	@grep -E '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

install:  ## core + test deps
	pip install -e ".[dev]"

test:  ## Python unit + tiny-model integration tests (CPU, no downloads, ~15 s)
	$(PY) -m pytest -q

test-js:  ## plugin unit tests (Node >= 18)
	node --test plugin/tests/*.test.mjs

test-e2e:  ## browser end-to-end test (needs playwright + Chrome/Chromium + ffmpeg)
	$(PY) -m pytest tests/e2e -m e2e -o addopts="" -q

check: lint test test-js smoke  ## everything that runs without a browser

lint:
	ruff check src scripts tests

# ---------------- Abhishek: data ----------------
data:  ## YTSeg -> data/processed (needs Hugging Face access)
	$(PY) scripts/prepare_ytseg.py --source hf
	$(PY) scripts/prepare_ytseg.py --source hf --splits test --variants ref wt wl

eda:  ## statistics + derived hyper-parameters
	$(PY) scripts/eda_ytseg.py

# ---------------- Abhishek: evaluation ----------------
seg-tune:  ## tune baselines on YTSeg val
	$(PY) scripts/evaluate_segmentation.py --config $(CFG) --split val --tune --max-videos 300
seg-test:  ## segmentation on YTSeg test (once)
	$(PY) scripts/evaluate_segmentation.py --config $(CFG) --split test
titles:  ## TF-IDF vs T5 titles on YTSeg test
	$(PY) scripts/evaluate_titles.py --config $(CFG)
retrieval-dev:  ## retrieval + segmentation ablation on 20 dev queries
	$(PY) scripts/evaluate_retrieval.py --config $(CFG) --split dev
retrieval-test:  ## ... on 40 test queries (once)
	$(PY) scripts/evaluate_retrieval.py --config $(CFG) --split test
asr-noise:  ## WER -> downstream degradation on YTSeg
	$(PY) scripts/asr_noise.py --config $(CFG) ytseg
report:  ## gather all tables into docs/report/results_tables.md
	$(PY) scripts/collect_results.py

demo:  ## baseline index + API (then in another shell: python scripts/serve_plugin.py; open :8080/plugin/)
	$(PY) scripts/build_baseline_index.py data/eval/transcripts/*.json
	$(PY) scripts/serve.py

# ---------------- synthetic end-to-end smoke test ----------------
smoke:  ## whole pipeline on synthetic data (~1 min, no downloads)
	rm -rf smoke && $(PY) scripts/make_smoke_data.py
	$(PY) scripts/prepare_ytseg.py --source smoke/raw --out smoke/processed --splits train val
	$(PY) scripts/prepare_ytseg.py --source smoke/raw --out smoke/processed --splits test --variants ref wt
	$(PY) scripts/eda_ytseg.py --processed smoke/processed --out smoke/eda
	$(PY) scripts/eval_set.py --eval-dir smoke/eval check-licenses
	$(PY) scripts/eval_set.py --eval-dir smoke/eval validate
	$(PY) scripts/eval_set.py --eval-dir smoke/eval split --n-dev 5
	$(PY) scripts/evaluate_segmentation.py --config smoke/eval_smoke.yaml --split val --tune
	$(PY) scripts/evaluate_segmentation.py --config smoke/eval_smoke.yaml --split test
	$(PY) scripts/evaluate_titles.py --config smoke/eval_smoke.yaml
	$(PY) scripts/evaluate_retrieval.py --config smoke/eval_smoke.yaml --split dev
	$(PY) scripts/asr_noise.py --config smoke/eval_smoke.yaml ytseg --n-boot 300
	$(PY) scripts/error_analysis.py --config smoke/eval_smoke.yaml --split dev
	@echo "smoke test OK"

smoke-models: smoke  ## smoke + Bijay's training and every model path on tiny offline models (~2 min, needs torch)
	HF_HUB_OFFLINE=1 $(PY) scripts/make_smoke_data.py --tiny-models
	HF_HUB_OFFLINE=1 $(PY) scripts/train_boundary.py --config smoke/boundary.yaml
	HF_HUB_OFFLINE=1 $(PY) scripts/train_title.py --config smoke/title.yaml
	HF_HUB_OFFLINE=1 $(PY) scripts/evaluate_segmentation.py --config smoke/eval_full.yaml --split val --tune
	HF_HUB_OFFLINE=1 $(PY) scripts/evaluate_segmentation.py --config smoke/eval_full.yaml --split test
	HF_HUB_OFFLINE=1 $(PY) scripts/evaluate_titles.py --config smoke/eval_full.yaml
	HF_HUB_OFFLINE=1 $(PY) scripts/evaluate_retrieval.py --config smoke/eval_full.yaml --split dev
	HF_HUB_OFFLINE=1 $(PY) scripts/asr_noise.py --config smoke/eval_full.yaml ytseg --n-boot 300
	HF_HUB_OFFLINE=1 $(PY) scripts/build_index.py smoke/eval/transcripts/*.json --config smoke/pipeline.yaml --out smoke/outputs/index.json
	$(PY) scripts/collect_results.py --out smoke/results_tables.md
	@echo "smoke-models OK (numbers are meaningless: random tiny models)"


.PHONY: help install test test-js test-e2e check smoke-models lint data eda seg-tune seg-test titles retrieval-dev retrieval-test asr-noise report demo smoke
