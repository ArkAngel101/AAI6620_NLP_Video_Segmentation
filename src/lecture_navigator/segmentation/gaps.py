"""Torch-free helpers for building sentence-gap inputs."""

from __future__ import annotations

import json
from pathlib import Path


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def make_gap_text(sentences: list[str], gap: int, left: int, right: int, sep: str) -> str:
    """Text for the gap between sentences[gap-1] and sentences[gap]."""
    left_ctx = " ".join(sentences[max(0, gap - left) : gap])
    right_ctx = " ".join(sentences[gap : gap + right])
    return f"{left_ctx} {sep} {right_ctx}"
