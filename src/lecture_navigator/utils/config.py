from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load a YAML config; shallow-merge `overrides` on top."""
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    with open(p) as f:
        cfg = yaml.safe_load(f) or {}
    if overrides:
        cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg
