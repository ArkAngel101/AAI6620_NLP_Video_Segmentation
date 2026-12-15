"""Integration tests that run the REAL torch / transformers / sentence-transformers code paths
on tiny randomly initialised models built offline (``lecture_navigator.testing.build_tiny_models``).

They check wiring (shapes, APIs, file formats, version compatibility), not quality. Skipped when
the ML stack is not installed; ~30 s on a laptop CPU.
"""

from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("sentence_transformers")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")  # transformers 5 would fetch hub kernels on GPU

from lecture_navigator.data.ytseg import prepare_split  # noqa: E402
from lecture_navigator.evaluation.factories import RetrieverBank  # noqa: E402
from lecture_navigator.segmentation.baselines import EmbeddingSimilaritySegmenter, LearnedSegmenter  # noqa: E402
from lecture_navigator.testing import build_tiny_models  # noqa: E402
from tests.conftest import make_segments  # noqa: E402

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return build_tiny_models(tmp_path_factory.mktemp("tiny"))


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    from tests.conftest import make_raw_video

    root = tmp_path_factory.mktemp("ytseg")
    for split, n in (("train", 8), ("val", 4)):
        raws = [make_raw_video(f"{split}{i}", [8, 10, 9], seed=i) for i in range(n)]
        (root / f"yt_seg.{split}.json").write_text("\n".join(json.dumps(r) for r in raws))
        prepare_split(root / f"yt_seg.{split}.json", split, root)
    return root


def _cfg_boundary(tiny, processed, out):
    from lecture_navigator.utils.config import load_config

    cfg = load_config("configs/boundary.yaml")
    cfg.update(model_name=tiny["bert"], train_file=str(processed / "ytseg_train.jsonl"),
               val_file=str(processed / "ytseg_val.jsonl"), output_dir=str(out), epochs=1, batch_size=8, max_length=64)
    return cfg


def test_boundary_training_and_learned_segmenter(tiny, processed, tmp_path):
    from lecture_navigator.segmentation.train import train

    train(_cfg_boundary(tiny, processed, tmp_path / "boundary"))
    best = tmp_path / "boundary" / "best"
    assert (best / "config.json").exists()
    seg = LearnedSegmenter(str(best), threshold=0.0, min_len=3, max_length=64)
    starts = seg.segment([f"sentence number {i} about hashing." for i in range(30)])
    assert starts[0] == 0 and starts == sorted(set(starts))


def test_title_training_and_generation(tiny, processed, tmp_path):
    from lecture_navigator.titling.generate import TitleGenerator
    from lecture_navigator.titling.train import train
    from lecture_navigator.utils.config import load_config

    cfg = load_config("configs/title.yaml")
    cfg.update(model_name=tiny["t5"], train_file=str(processed / "ytseg_titles_train.jsonl"),
               val_file=str(processed / "ytseg_titles_val.jsonl"), output_dir=str(tmp_path / "title"),
               epochs=1, batch_size=4, max_input_len=64)
    train(cfg)
    titles = TitleGenerator(str(tmp_path / "title" / "best")).generate(["gradient descent updates the weights"] * 3)
    assert len(titles) == 3 and all(isinstance(t, str) for t in titles)


@pytest.mark.parametrize("method", ["dense", "dense_rerank", "hybrid", "hybrid_norerank", "bm25"])
def test_retriever_bank_real_models(tiny, lecture, method):
    bank = RetrieverBank({"embedding_model": tiny["sbert"], "reranker_model": tiny["cross_encoder"], "recall_k": 4, "rrf_k": 60})
    segs = make_segments(lecture, [0, 12, 24, 36])
    r = bank.get(method, "L1", segs, lecture, tag="gold")
    res = r.search("eigenvalues of a matrix", top_k=3)
    if method == "bm25":  # lexical: only segments sharing a query term are returned
        assert 1 <= len(res) <= 3 and [x.rank for x in res] == list(range(1, len(res) + 1))
    else:
        assert [x.rank for x in res] == [1, 2, 3]
    # one encoder instance shared across lectures (no per-lecture model reload)
    if method == "dense":
        r2 = bank.get("dense", "L2", segs, lecture, tag="gold")
        assert r2.model is r.model and r2 is not r


def test_embedding_baseline_with_sentence_transformer(tiny, lecture):
    seg = EmbeddingSimilaritySegmenter(model_name=tiny["sbert"], window=3, min_len=5)
    starts = seg.segment([s.text for s in lecture.sentences])
    assert starts[0] == 0 and all(b - a >= 5 for a, b in zip(starts, starts[1:]))
