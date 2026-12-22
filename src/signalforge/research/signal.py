"""Signal evaluation: information coefficient, quantile spread, bootstrap CIs.

The information coefficient is the standard measure of a cross-sectional signal's
predictive power: each day, rank assets by the feature and by the realized return,
and take the rank (Spearman) correlation; the IC is the mean of that daily series.
Rank correlation, not Pearson, because a signal is judged on ordering (which names
to overweight), not on hitting a return level, and ranks are robust to the fat tails
and outliers that defects produce.

Confidence intervals come from a moving-block bootstrap over the daily IC series,
not an i.i.d. bootstrap, because daily ICs are serially correlated (overlapping
features, persistent regimes). Resampling blocks preserves that local dependence;
resampling single days would understate the sampling error and manufacture false
significance, which the project's honesty rules forbid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.stats import rankdata


@dataclass(frozen=True)
class ICResult:
    feature: str
    mean_ic: float
    ic_std: float
    ic_t_stat: float
    n_days: int
    daily_ic: np.ndarray  # the per-day series, for bootstrapping


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman correlation as Pearson on ranks; NaN if degenerate."""

    if len(x) < 3:
        return np.nan
    rx = rankdata(x)
    ry = rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def information_coefficient(
    df: pl.DataFrame,
    feature: str,
    *,
    target: str = "log_return",
    min_names: int = 5,
) -> ICResult:
    """Mean daily cross-sectional rank IC of feature vs target.

    Only days with at least min_names valid (feature, target) pairs contribute, so a
    sparse cross-section at the start of history does not produce noise ICs.
    """

    sub = df.select(["date", feature, target]).drop_nulls()
    daily = []
    for (_date,), group in sub.group_by(["date"], maintain_order=True):
        f = group[feature].to_numpy()
        t = group[target].to_numpy()
        if len(f) < min_names:
            continue
        ic = _spearman(f, t)
        if not np.isnan(ic):
            daily.append(ic)

    arr = np.asarray(daily, dtype=float)
    n = len(arr)
    mean_ic = float(arr.mean()) if n else np.nan
    ic_std = float(arr.std(ddof=1)) if n > 1 else np.nan
    # IC t-stat treats the daily IC series as the sample; it is a quick significance
    # read, deliberately not the final word (see the block bootstrap below).
    t_stat = float(mean_ic / (ic_std / np.sqrt(n))) if n > 1 and ic_std > 0 else np.nan
    return ICResult(feature=feature, mean_ic=mean_ic, ic_std=ic_std,
                    ic_t_stat=t_stat, n_days=n, daily_ic=arr)


def quantile_spread_sharpe(
    df: pl.DataFrame,
    feature: str,
    *,
    target: str = "log_return",
    quantiles: int = 5,
    min_names: int = 10,
    periods_per_year: int = 252,
) -> float:
    """Annualized Sharpe of a daily long-top/short-bottom quantile portfolio.

    Each day, go long the top feature quantile and short the bottom, equally
    weighted, and realize the target return. The feature is predetermined and the
    target is contemporaneous, so the portfolio is tradable without look-ahead. NaN
    if too few days clear the min_names gate.
    """

    sub = df.select(["date", feature, target]).drop_nulls()
    daily_ret = []
    for (_date,), group in sub.group_by(["date"], maintain_order=True):
        if group.height < min_names:
            continue
        f = group[feature].to_numpy()
        t = group[target].to_numpy()
        ranks = rankdata(f, method="ordinal")
        cut = len(f) / quantiles
        top = t[ranks > len(f) - cut]
        bottom = t[ranks <= cut]
        if len(top) == 0 or len(bottom) == 0:
            continue
        daily_ret.append(float(top.mean() - bottom.mean()))

    arr = np.asarray(daily_ret, dtype=float)
    if len(arr) < 2 or arr.std(ddof=1) == 0:
        return np.nan
    return float(arr.mean() / arr.std(ddof=1) * np.sqrt(periods_per_year))


def block_bootstrap_ci(
    series: np.ndarray,
    rng: np.random.Generator,
    *,
    block_size: int = 20,
    n_boot: int = 2000,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Moving-block-bootstrap CI for the mean of a serially dependent series.

    rng is explicit: like every stochastic function in the project, this never
    touches global random state, so a reported CI is reproducible from its seed.
    """

    n = len(series)
    if n < block_size or n == 0:
        return (np.nan, np.nan)
    n_blocks = int(np.ceil(n / block_size))
    max_start = n - block_size
    means = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        sample = np.concatenate([series[s:s + block_size] for s in starts])[:n]
        means[b] = sample.mean()
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return (lo, hi)
