"""Tests for the signal-evaluation layer."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from signalforge.features import add_features
from signalforge.ingestion import SyntheticConfig, SyntheticOHLCVGenerator
from signalforge.research import (
    block_bootstrap_ci,
    information_coefficient,
    quantile_spread_sharpe,
)


def _features(phi: float, n_tickers: int = 30):
    g = SyntheticOHLCVGenerator(SyntheticConfig(seed=2024, momentum_phi=phi))
    tickers = [f"T{i:02d}" for i in range(n_tickers)]
    return add_features(g.generate_many(tickers, date(2015, 1, 2), date(2022, 12, 31)))


def test_planted_momentum_has_positive_ic_null_has_none():
    ic_signal = information_coefficient(_features(phi=0.2), "mom_20")
    ic_null = information_coefficient(_features(phi=0.0), "mom_20")
    assert ic_signal.mean_ic > ic_null.mean_ic
    assert ic_signal.mean_ic > 0.0
    assert abs(ic_null.mean_ic) < 0.02  # a random walk has no cross-sectional IC
    assert ic_signal.n_days > 100


def test_momentum_ic_t_stat_significant_under_alpha():
    ic = information_coefficient(_features(phi=0.25), "mom_20")
    assert ic.ic_t_stat > 3.0  # strong planted signal is clearly significant


def test_quantile_spread_sharpe_positive_under_momentum():
    sharpe = quantile_spread_sharpe(_features(phi=0.25), "mom_20")
    assert sharpe > 0.0


def test_block_bootstrap_ci_brackets_mean_and_is_reproducible():
    ic = information_coefficient(_features(phi=0.2), "mom_20")
    lo1, hi1 = block_bootstrap_ci(ic.daily_ic, np.random.default_rng(1))
    lo2, hi2 = block_bootstrap_ci(ic.daily_ic, np.random.default_rng(1))
    assert (lo1, hi1) == (lo2, hi2)  # explicit rng => reproducible
    assert lo1 <= ic.mean_ic <= hi1
    # Strong signal: the CI should sit above zero.
    assert lo1 > 0.0


def test_ic_undefined_on_empty():
    empty = pl.DataFrame(schema={"date": pl.Date, "mom_20": pl.Float64, "log_return": pl.Float64})
    ic = information_coefficient(empty, "mom_20")
    assert ic.n_days == 0
    assert np.isnan(ic.mean_ic)
