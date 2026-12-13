"""Version shims for third-party APIs that changed between supported releases."""

from __future__ import annotations

import inspect
from functools import lru_cache


@lru_cache(maxsize=1)
def _training_arg_names() -> frozenset[str]:
    from transformers import TrainingArguments

    return frozenset(inspect.signature(TrainingArguments.__init__).parameters)


def warmup_kwargs(ratio: float) -> dict:
    """``warmup_ratio`` was removed in transformers 5; there ``warmup_steps`` takes a float ratio."""
    if "warmup_ratio" in _training_arg_names():
        return {"warmup_ratio": ratio}
    return {"warmup_steps": float(ratio)}
