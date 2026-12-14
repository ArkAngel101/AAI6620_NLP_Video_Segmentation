#!/usr/bin/env python
"""Generate a tiny SYNTHETIC dataset so the whole pipeline can be smoke-tested in ~1 minute
on a laptop with no downloads. Never report numbers from it.

    python scripts/make_smoke_data.py --config configs/eval.yaml   # settings: the config's `smoke` section
    make smoke                                                      # then runs every stage on it

Writes <out>/eval_smoke.yaml (every stage, CPU, no downloads) and, when tiny models are built,
<out>/eval_full.yaml + boundary/title/pipeline configs that exercise every model path.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import random
from pathlib import Path

import yaml

from lecture_navigator.testing import TOPICS, make_raw_video, topic_sentence
from lecture_navigator.utils.config import load_config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/eval.yaml")
    base = load_config(ap.parse_args(argv).config)
    sm = base["smoke"]
    root = Path(sm["out"])
    rng = random.Random(0)
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for split, n in sm["videos"].items():
        vids = []
        for i in range(n):
            k = rng.randint(3, 6)
            vids.append(make_raw_video(f"{split}{i:03d}", [rng.randint(8, 20) for _ in range(k)], rng.sample(list(TOPICS), k), seed=rng.randint(0, 999)))
        (raw / f"yt_seg.{split}.json").write_text("\n".join(json.dumps(v) for v in vids))

    ev = root / "eval"
    (ev / "transcripts").mkdir(parents=True, exist_ok=True)
    lectures, queries = [], []
    for li in range(sm["lectures"]):
        topics = rng.sample(list(TOPICS), 5)
        sents, t, spans = [], 0.0, []
        for topic in topics:
            t0 = t
            for _ in range(rng.randint(15, 25)):
                d = rng.uniform(3, 8)
                sents.append({"text": topic_sentence(rng, topic, 12), "start": round(t, 2), "end": round(t + d - 0.3, 2)})
                t += d
            spans.append((topic, t0, t))
        lid = f"smoke-lec{li}"
        (ev / "transcripts" / f"{lid}.json").write_text(json.dumps({"lecture_id": lid, "video_url": None, "sentences": sents}))
        lectures.append({"lecture_id": lid, "title": f"Smoke lecture {li}", "video_url": "https://example.org/v.mp4",
                         "download_url": "https://example.org/v.mp4", "license": "CC BY-NC-SA 4.0",
                         "license_evidence_url": "https://example.org", "license_checked_by": "smoke", "license_checked_on": "2026-12-01"})
        for qi, (topic, a, b) in enumerate(spans):
            words = rng.sample(TOPICS[topic], 3)
            queries.append({"query_id": f"q{li}{qi}", "lecture_id": lid, "query": f"what does the lecture say about {' and '.join(words)}",
                            "answer_start": round(a, 1), "answer_end": round(min(b, a + 90), 1)})
    (ev / "lectures.yaml").write_text(yaml.safe_dump({"lectures": lectures}, sort_keys=False))
    with open(ev / "queries_all.jsonl", "w") as f:
        f.writelines(json.dumps(q) + "\n" for q in queries)

    cfg = copy.deepcopy(base)
    cfg.update(n_boot=sm["n_boot"], out_dir=f"{root}/results",
               run=["prepare", "eda", "eval_set", "segmentation", "titles", "retrieval", "asr_noise", "error_analysis", "collect"])
    cfg["paths"].update({
        "processed": f"{root}/processed", "eda": f"{root}/eda/ytseg_eda.json", "tuned": f"{root}/results/tuned_segmenters.json",
        "eval_dir": str(ev), "lectures": f"{ev}/lectures.yaml", "transcripts": f"{ev}/transcripts", "media": f"{ev}/media",
        "asr_cache": f"{root}/cache/asr", "query_sheet": f"{ev}/queries.csv", "queries_all": f"{ev}/queries_all.jsonl",
        "queries_dev": f"{ev}/queries_dev.jsonl", "queries_test": f"{ev}/queries_test.jsonl",
        "peer_sheet": f"{ev}/peer/peer_sheet.csv", "peer_answers": f"{ev}/peer/peer_answers.csv",
        "user_logs": f"{root}/usertest/*.json", "sus": f"{root}/usertest/sus.csv",
        "index": f"{root}/index.json", "report_tables": f"{root}/results_tables.md",
    })
    cfg["data"].update(source=str(raw), splits={"train": ["ref"], "val": ["ref"], "test": ["ref", "wt"]}, max_videos=None)
    cfg["eval_set"].update(steps=["check-licenses", "validate", "split"], n_dev=5)
    cfg["segmentation"].update(tune_split="val", splits={"val": None, "test": None})
    cfg["segmentation"]["methods"] = {k: v for k, v in cfg["segmentation"]["methods"].items() if k in ("fixed", "texttiling")}
    cfg["titles"].update(splits=["val"], bertscore=False, rating_sheet=False, rating_files=[])
    cfg["retrieval"].update(split="dev", retrievers=["keyword", "bm25"], segmenters=["fixed_time", "texttiling"])  # no model downloads
    cfg["asr_noise"].update(tasks=["ytseg"], segmenters=["fixed", "texttiling"], variants=["wt"], n_boot=300)
    cfg["error_analysis"].update(split="dev", system=None)
    (root / "eval_smoke.yaml").write_text("# generated by scripts/make_smoke_data.py\n" + yaml.safe_dump(cfg, sort_keys=False))
    tiny = sm["tiny_models"]
    if tiny == "auto":
        tiny = importlib.util.find_spec("torch") is not None
    if tiny:
        write_tiny_model_configs(root, cfg)
    print(f"synthetic data -> {root}/  (config: {root}/eval_smoke.yaml)")
    return 0


def write_tiny_model_configs(root: Path, base_cfg: dict) -> None:
    """Tiny random models + configs: train_boundary / train_title / all evaluation methods / API."""
    from lecture_navigator.testing import build_tiny_models

    m = build_tiny_models(root / "models")
    tpl = base_cfg["smoke"]["templates"]  # Bijay's configs, copied and pointed at the tiny models
    out = root / "outputs"
    b = yaml.safe_load(Path(tpl["boundary"]).read_text())
    b.update(model_name=m["bert"], train_file=f"{root}/processed/ytseg_train.jsonl", val_file=f"{root}/processed/ytseg_val.jsonl",
             output_dir=str(out / "boundary"), epochs=1, batch_size=16, max_length=64)
    (root / "boundary.yaml").write_text(yaml.safe_dump(b))
    t = yaml.safe_load(Path(tpl["title"]).read_text())
    t.update(model_name=m["t5"], train_file=f"{root}/processed/ytseg_titles_train.jsonl", val_file=f"{root}/processed/ytseg_titles_val.jsonl",
             output_dir=str(out / "title"), epochs=1, batch_size=8, max_input_len=64)
    (root / "title.yaml").write_text(yaml.safe_dump(t))

    c = copy.deepcopy(base_cfg)
    c["run"] = ["segmentation", "titles", "retrieval", "asr_noise", "collect"]
    c["segmentation"]["methods"] = {
        "fixed": {"window": "auto"},
        "texttiling": {"block_size": 6, "smoothing": 1, "cutoff": "hc", "min_len": "auto"},
        "embedding": {"window": 3, "smoothing": 1, "cutoff": "hc", "min_len": "auto", "model_name": m["sbert"]},
        "learned": {"model_dir": str(out / "boundary" / "best"), "threshold": 0.5, "min_len": 10, "local_window": 5, "boundary_config": str(root / "boundary.yaml")},
    }
    c["segmentation"]["grid"] = {"texttiling": {"block_size": [4, 6]}, "embedding": {"window": [2, 3]}, "learned": {"threshold": [0.3, 0.5]}}
    c["retrieval"].update(segmenters=["fixed_time", "texttiling", "embedding", "learned"],
                          retrievers=["keyword", "bm25", "dense", "dense_rerank", "hybrid"],
                          embedding_model=m["sbert"], reranker_model=m["cross_encoder"], titles="t5")
    c["titles"]["t5_model_dir"] = str(out / "title" / "best")
    c["asr_noise"].update(segmenters=["fixed", "texttiling", "embedding", "learned"], retriever="dense")
    (root / "eval_full.yaml").write_text(yaml.safe_dump(c, sort_keys=False))

    p = yaml.safe_load(Path(tpl["pipeline"]).read_text())
    p["index_path"] = str(out / "index.json")
    p["segmentation"].update(model_dir=str(out / "boundary" / "best"), max_length=64)
    p["titling"]["model_dir"] = str(out / "title" / "best")
    p["retrieval"].update(embedding_model=m["sbert"], reranker_model=m["cross_encoder"])
    (root / "pipeline.yaml").write_text(yaml.safe_dump(p))
    print(f"tiny models -> {root}/models ; configs -> {root}/{{boundary,title,eval_full,pipeline}}.yaml")


if __name__ == "__main__":
    raise SystemExit(main())
