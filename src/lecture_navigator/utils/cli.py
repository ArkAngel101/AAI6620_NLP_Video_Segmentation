"""Helpers shared by the command-line scripts."""

from __future__ import annotations

import logging
from pathlib import Path


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


def checkpoint_exists(model_dir: str | Path) -> bool:
    """True if ``model_dir`` holds a saved Hugging Face model (``config.json``)."""
    return (Path(model_dir) / "config.json").is_file()
