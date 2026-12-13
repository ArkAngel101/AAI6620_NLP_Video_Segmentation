"""Common interface for title generators (T5 and the TF-IDF baseline)."""

from __future__ import annotations

from typing import Protocol


class Titler(Protocol):
    def generate(self, texts: list[str]) -> list[str]:
        """One title per segment text, same order."""
        ...
