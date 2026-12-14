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

# ---------------- Abhishek: every experiment, driven by $(CFG) only ----------------
run:  ## run a named profile from $(CFG): make run PROFILE=dev (dev|queries|peer|agreement|usertest|final_test|full)
	$(PY) scripts/run.py --config $(CFG) $(if $(PROFILE),--profile $(PROFILE))

serve-plugin:  ## the whole demo on one port (:8080): plugin page + search API at /api (plugin_server in $(CFG))
	$(PY) scripts/serve_plugin.py --config $(CFG)

app: serve-plugin  ## same as serve-plugin

demo:  ## search API alone on :8000 (not needed for the plugin: make serve-plugin includes it at /api)
	$(PY) scripts/serve.py

# ---------------- synthetic end-to-end smoke test ----------------
smoke:  ## every stage on synthetic data (~1 min, no downloads)
	rm -rf smoke && $(PY) scripts/make_smoke_data.py --config $(CFG)
	$(PY) scripts/run.py --config smoke/eval_smoke.yaml
	@echo "smoke test OK"

smoke-models: smoke  ## smoke + Bijay's training and every model path on tiny offline models (~2 min, needs torch)
	HF_HUB_OFFLINE=1 $(PY) scripts/train_boundary.py --config smoke/boundary.yaml
	HF_HUB_OFFLINE=1 $(PY) scripts/train_title.py --config smoke/title.yaml
	HF_HUB_OFFLINE=1 $(PY) scripts/run.py --config smoke/eval_full.yaml
	HF_HUB_OFFLINE=1 $(PY) scripts/build_index.py smoke/eval/transcripts/*.json --config smoke/pipeline.yaml --out smoke/outputs/index.json
	@echo "smoke-models OK (numbers are meaningless: random tiny models)"


.PHONY: help install test test-js test-e2e check lint run serve-plugin demo smoke smoke-models
