"""Whisper transcription with word-level timestamps and an on-disk cache (proposal Risk 1).

Backend: ``faster-whisper`` (CTranslate2) -- ~4x faster than openai-whisper at equal accuracy,
runs int8 on CPU and float16 on a Colab T4. ``pip install -e .[asr]``.

Cache key = sha1(audio bytes) + model + decoding options, so re-running never re-transcribes
the same audio with the same settings, and changing the model never silently reuses old output.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from lecture_navigator.asr.sentences import Word, words_to_sentences
from lecture_navigator.schemas import Transcript
from lecture_navigator.utils.io import read_json, sha1_file, sha1_text, write_json

log = logging.getLogger(__name__)


@dataclass
class WhisperConfig:
    model: str = "small"  # tiny | base | small | medium | large-v3 | distil-large-v3
    language: str = "en"
    beam_size: int = 5
    vad_filter: bool = True  # skip long silences (lecture pauses) -> fewer hallucinations
    condition_on_previous_text: bool = False  # avoids repetition loops on long audio
    initial_prompt: str | None = None  # e.g. course vocabulary: "eigenvalue, backpropagation"
    device: str = "auto"
    compute_type: str = "auto"  # float16 on GPU, int8 on CPU
    sentence_opts: dict = field(default_factory=dict)

    def cache_tag(self) -> str:
        d = asdict(self)
        for k in ("device", "compute_type", "sentence_opts"):
            d.pop(k)
        return sha1_text(repr(sorted(d.items())))[:12]


class WhisperTranscriber:
    def __init__(self, cfg: WhisperConfig | None = None, cache_dir: str | Path = "data/cache/asr"):
        self.cfg = cfg or WhisperConfig()
        self.cache_dir = Path(cache_dir)
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            device, compute = self.cfg.device, self.cfg.compute_type
            if device == "auto":
                try:
                    import torch

                    device = "cuda" if torch.cuda.is_available() else "cpu"
                except ImportError:
                    device = "cpu"
            if compute == "auto":
                compute = "float16" if device == "cuda" else "int8"
            log.info("loading faster-whisper %s on %s (%s)", self.cfg.model, device, compute)
            self._model = WhisperModel(self.cfg.model, device=device, compute_type=compute)
        return self._model

    def _cache_path(self, audio_path: Path) -> Path:
        return self.cache_dir / f"{sha1_file(audio_path)[:16]}_{self.cfg.model.replace('/', '_')}_{self.cfg.cache_tag()}.json"

    def transcribe_words(self, audio_path: str | Path) -> tuple[list[Word], dict]:
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(audio_path)
        cp = self._cache_path(audio_path)
        if cp.exists():
            data = read_json(cp)
            return [Word(**w) for w in data["words"]], data["info"]
        t0 = time.time()
        segments, info = self.model.transcribe(
            str(audio_path),
            language=self.cfg.language,
            beam_size=self.cfg.beam_size,
            vad_filter=self.cfg.vad_filter,
            word_timestamps=True,
            condition_on_previous_text=self.cfg.condition_on_previous_text,
            initial_prompt=self.cfg.initial_prompt,
        )
        words: list[Word] = []
        for seg in segments:  # generator: decoding happens here
            if seg.words:
                words += [Word(w.word, float(w.start), float(w.end)) for w in seg.words]
            else:  # fall back to segment timing, spread evenly over its words
                toks = seg.text.split()
                step = (seg.end - seg.start) / max(1, len(toks))
                words += [Word(" " + t, seg.start + i * step, seg.start + (i + 1) * step) for i, t in enumerate(toks)]
        meta = {
            "model": self.cfg.model,
            "language": getattr(info, "language", self.cfg.language),
            "duration": float(getattr(info, "duration", 0.0) or 0.0),
            "seconds": round(time.time() - t0, 1),
            "config": asdict(self.cfg),
            "audio_sha1": sha1_file(audio_path),
        }
        write_json(cp, {"info": meta, "words": [asdict(w) for w in words]})
        return words, meta

    def transcribe(self, audio_path: str | Path, lecture_id: str, video_url: str | None = None) -> tuple[Transcript, dict]:
        words, meta = self.transcribe_words(audio_path)
        sents = words_to_sentences(words, **self.cfg.sentence_opts)
        return Transcript(lecture_id=lecture_id, sentences=sents, video_url=video_url), meta
