"""Statistics for small evaluation sets: bootstrap CIs, paired bootstrap tests, Cohen's kappa.

With 40 test queries a 95% CI on Recall@1 is roughly +/-0.15, so *differences* between systems
must be tested on paired per-query scores (``paired_bootstrap``), not by eyeballing whether two
marginal CIs overlap. Every function is seeded and deterministic.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class CI:
    estimate: float
    low: float
    high: float
    n: int
    level: float = 0.95

    def fmt(self, digits: int = 3) -> str:
        return f"{self.estimate:.{digits}f} [{self.low:.{digits}f}, {self.high:.{digits}f}]"

    def to_dict(self) -> dict:
        return asdict(self)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 10_000, level: float = 0.95, seed: int = 0
) -> CI:
    """Percentile bootstrap CI of the mean of per-item scores (vectorised)."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    n = x.size
    if n == 0:
        return CI(float("nan"), float("nan"), float("nan"), 0, level)
    idx = _rng(seed).integers(0, n, size=(n_boot, n))
    means = x[idx].mean(axis=1)
    a = (1 - level) / 2
    return CI(float(x.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1 - a)), n, level)


def bootstrap_ci_fn(
    n_items: int,
    statistic: Callable[[np.ndarray], float],
    n_boot: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> CI:
    """Bootstrap CI of an arbitrary statistic computed from resampled item *indices*.

    Use for non-mean statistics, e.g. micro-averaged boundary F1, which pools TP/FP/FN across
    documents and therefore must be recomputed on each resample.
    """
    if n_items == 0:
        return CI(float("nan"), float("nan"), float("nan"), 0, level)
    rng = _rng(seed)
    full = statistic(np.arange(n_items))
    stats = np.array([statistic(rng.integers(0, n_items, size=n_items)) for _ in range(n_boot)])
    a = (1 - level) / 2
    return CI(float(full), float(np.nanquantile(stats, a)), float(np.nanquantile(stats, 1 - a)), n_items, level)


@dataclass
class PairedResult:
    mean_diff: float  # mean(a - b)
    low: float
    high: float
    p_value: float  # two-sided
    n: int
    wins: int
    losses: int
    ties: int

    def to_dict(self) -> dict:
        return asdict(self)


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_boot: int = 10_000, level: float = 0.95, seed: int = 0
) -> PairedResult:
    """Paired bootstrap on per-item differences a_i - b_i.

    p-value: two-sided, using the shifted-null method (Efron & Tibshirani 1993, sec 16.4): the
    proportion of bootstrap mean differences, re-centred at 0, at least as extreme as observed.
    """
    xa, xb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if xa.shape != xb.shape:
        raise ValueError("paired samples must have the same length")
    keep = ~(np.isnan(xa) | np.isnan(xb))
    d = xa[keep] - xb[keep]
    n = d.size
    if n == 0:
        return PairedResult(float("nan"), float("nan"), float("nan"), float("nan"), 0, 0, 0, 0)
    obs = d.mean()
    idx = _rng(seed).integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    centred = boots - obs
    # identical systems -> p = 1; otherwise never report p = 0 from a finite resample
    p = 1.0 if obs == 0 else max(float((np.abs(centred) >= abs(obs) - 1e-12).mean()), 1.0 / n_boot)
    return PairedResult(
        float(obs), float(lo), float(hi), p, n,
        int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum()),
    )


def holm_bonferroni(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm step-down correction for several system-vs-baseline comparisons."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running_max, still_rejecting = {}, 0.0, True
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running_max, (m - i) * p))
        running_max = adj
        reject = still_rejecting and adj <= alpha
        still_rejecting = reject
        out[k] = {"p": p, "p_holm": adj, "reject": reject}
    return out


def cohens_kappa(a: Sequence, b: Sequence) -> float:
    """Cohen's kappa for two raters over the same items (any hashable labels)."""
    if len(a) != len(b):
        raise ValueError("raters must label the same items")
    n = len(a)
    if n == 0:
        return float("nan")
    labels = sorted(set(a) | set(b), key=str)
    ix = {lab: i for i, lab in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)))
    for x, y in zip(a, b):
        m[ix[x], ix[y]] += 1
    po = np.trace(m) / n
    pe = float((m.sum(0) * m.sum(1)).sum()) / n**2
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return float((po - pe) / (1 - pe))


def kappa_label(k: float) -> str:
    """Landis & Koch (1977) descriptive band."""
    if np.isnan(k):
        return "n/a"
    for hi, name in [(0.0, "poor"), (0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")]:
        if k <= hi:
            return name
    return "almost perfect"
