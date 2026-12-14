"""Shared synthetic fixtures. No network, no model downloads: every test runs on CPU in seconds."""

from __future__ import annotations

import os

# Tests never download models: fail fast instead of waiting on Hugging Face Hub retries.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import random  # noqa: E402

import numpy as np
import pytest

from lecture_navigator.schemas import Segment, Sentence, Transcript
from lecture_navigator.testing import TOPICS, make_raw_video, topic_sentence  # noqa: F401 (re-exported for tests)


@pytest.fixture
def raw_videos() -> list[dict]:
    rng = random.Random(1)
    vids = []
    for v in range(12):
        k = rng.randint(2, 5)
        sizes = [rng.randint(6, 14) for _ in range(k)]
        topics = rng.sample(list(TOPICS), k)
        vids.append(make_raw_video(f"vid{v:02d}", sizes, topics, seed=v))
    return vids


@pytest.fixture
def lecture() -> Transcript:
    """A synthetic 4-topic lecture, 12 sentences per topic, 5 s per sentence."""
    rng = random.Random(7)
    sents, t = [], 0.0
    for topic in ["gradient", "backprop", "eigen", "bayes"]:
        for _ in range(12):
            sents.append(Sentence(text=topic_sentence(rng, topic), start=t, end=t + 4.5))
            t += 5.0
    return Transcript(lecture_id="L1", sentences=sents, video_url="https://example.org/v.mp4")


def make_segments(transcript: Transcript, starts: list[int]) -> list[Segment]:
    from lecture_navigator.segmentation.predict import sentences_to_segments

    return sentences_to_segments(transcript.lecture_id, transcript.sentences, starts)


class BagOfTopicsEncoder:
    """Deterministic stand-in for a sentence encoder: one dimension per topic vocabulary."""

    def __init__(self):
        self.vocab = {w: i for i, t in enumerate(TOPICS) for w in TOPICS[t]}

    def __call__(self, texts: list[str]) -> np.ndarray:
        out = np.full((len(texts), len(TOPICS)), 1e-3)
        for r, text in enumerate(texts):
            for w in text.lower().replace(".", "").split():
                if w in self.vocab:
                    out[r, self.vocab[w]] += 1
        return out / np.linalg.norm(out, axis=1, keepdims=True)


@pytest.fixture
def encoder() -> BagOfTopicsEncoder:
    return BagOfTopicsEncoder()


def _merge(base: dict, over: dict) -> dict:
    """Section-level merge: keys inside a config section are replaced whole."""
    for k, v in over.items():
        base[k] = {**base[k], **v} if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return base


@pytest.fixture
def run_stages(tmp_path):
    """``run_stages({...overrides})`` -> exit code of scripts/run.py on configs/eval.yaml with the
    overrides merged into each section (the way a user would edit the config)."""
    import copy
    import importlib.util
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("run_script", root / "scripts" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    base = yaml.safe_load((root / "configs" / "eval.yaml").read_text())

    def run(overrides: dict) -> int:
        p = tmp_path / "config.yaml"
        p.write_text(yaml.safe_dump(_merge(copy.deepcopy(base), overrides)))
        return mod.main(["--config", str(p)])

    return run
