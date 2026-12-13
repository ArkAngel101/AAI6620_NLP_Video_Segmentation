"""Whisper transcription flow (with a fake faster-whisper backend), caching, the transcribe CLI,
and the Hugging Face parquet layout of YTSeg."""

from __future__ import annotations

import json
import sys
import types
from types import SimpleNamespace

import pytest
import yaml

from lecture_navigator.asr.whisper import WhisperConfig, WhisperTranscriber
from lecture_navigator.data.ytseg import iter_raw_records, prepare_split
from lecture_navigator.testing import make_raw_video

CALLS = {"n": 0}


class FakeWhisperModel:
    """Mimics faster_whisper.WhisperModel.transcribe(): (segment generator, info)."""

    def __init__(self, name, device="cpu", compute_type="int8"):
        self.name = name

    def transcribe(self, path, **kw):
        assert kw["word_timestamps"] is True
        CALLS["n"] += 1
        words = "Today we study gradient descent. The learning rate controls the step size. Next topic.".split()
        ws = [SimpleNamespace(word=" " + w, start=i * 0.5, end=i * 0.5 + 0.4) for i, w in enumerate(words)]
        seg = SimpleNamespace(words=ws, text=" ".join(words), start=0.0, end=len(words) * 0.5)
        return iter([seg]), SimpleNamespace(language="en", duration=len(words) * 0.5)


@pytest.fixture
def fake_whisper(monkeypatch):
    mod = types.ModuleType("faster_whisper")
    mod.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", mod)
    CALLS["n"] = 0
    return mod


def test_transcriber_sentences_and_cache(tmp_path, fake_whisper):
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"not really audio")
    tr = WhisperTranscriber(WhisperConfig(model="tiny", device="cpu"), cache_dir=tmp_path / "cache")
    t, meta = tr.transcribe(audio, "lec1")
    assert [s.text for s in t.sentences] == [
        "Today we study gradient descent.", "The learning rate controls the step size.", "Next topic."]
    assert t.sentences[1].start == pytest.approx(2.5) and meta["model"] == "tiny"
    WhisperTranscriber(WhisperConfig(model="tiny", device="cpu"), cache_dir=tmp_path / "cache").transcribe(audio, "lec1")
    assert CALLS["n"] == 1  # second run served from cache
    WhisperTranscriber(WhisperConfig(model="small", device="cpu"), cache_dir=tmp_path / "cache").transcribe(audio, "lec1")
    assert CALLS["n"] == 2  # different model -> not reused


def test_transcribe_cli_manifest_and_licence_gate(tmp_path, fake_whisper, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("transcribe_cli", "scripts/transcribe.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    audio = tmp_path / "a.mp4"
    audio.write_bytes(b"x")
    good = {"lecture_id": "ok", "audio_path": str(audio), "video_url": "https://y", "license": "CC BY-NC-SA 4.0",
            "license_evidence_url": "https://ocw", "license_checked_by": "AT", "license_checked_on": "2026-11-01"}
    bad = dict(good, lecture_id="bad", license="All rights reserved")
    (tmp_path / "lectures.yaml").write_text(yaml.safe_dump({"lectures": [good, bad]}))
    rc = cli.main(["--manifest", str(tmp_path / "lectures.yaml"), "--out", str(tmp_path / "tr"),
                   "--cache-dir", str(tmp_path / "c"), "--model", "tiny"])
    assert rc == 0
    assert (tmp_path / "tr" / "ok.json").exists() and not (tmp_path / "tr" / "bad.json").exists()
    t = json.loads((tmp_path / "tr" / "ok.json").read_text())
    assert t["lecture_id"] == "ok" and t["video_url"] == "https://y" and len(t["sentences"]) == 3


def test_hf_parquet_layout(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    raws = [make_raw_video(f"v{i}", [5, 6, 7], seed=i) for i in range(4)]
    (tmp_path / "text").mkdir()
    pq.write_table(pa.Table.from_pylist(raws), tmp_path / "text" / "test-00000-of-00001.parquet")
    assert len(list(iter_raw_records(tmp_path, "test"))) == 4
    rep = prepare_split(tmp_path, "test", tmp_path / "out")
    assert rep["variants"]["ref"]["videos_kept"] == 4
