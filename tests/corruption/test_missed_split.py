"""Tests for the missed-split injector."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import polars as pl

from signalforge.corruption import MissedSplitInjector
from signalforge.ingestion import SyntheticConfig, SyntheticOHLCVGenerator


def _clean(tickers=("AAA", "BBB")) -> pl.DataFrame:
    g = SyntheticOHLCVGenerator(SyntheticConfig(seed=7))
    return g.generate_many(list(tickers), date(2020, 1, 1), date(2021, 12, 31))


def test_only_split_bar_return_changes():
    """Uniform tail scaling: exactly one return per ticker shifts, by log_ratio."""

    clean = _clean(tickers=("AAA",)).sort("date")
    log_ratio = math.log(0.5)
    res = MissedSplitInjector(log_ratio=log_ratio).inject(clean, np.random.default_rng(1))
    corr = res.corrupted.sort("date")

    clean_ret = np.log(clean["close"].to_numpy()[1:] / clean["close"].to_numpy()[:-1])
    corr_ret = np.log(corr["close"].to_numpy()[1:] / corr["close"].to_numpy()[:-1])
    diff = corr_ret - clean_ret

    split_date = res.ground_truth["date"][0]
    dates = corr["date"].to_list()
    split_pos = dates.index(split_date)  # return index is pos-1 in the diff array
    # Exactly one return moved, at the split bar, by log_ratio.
    moved = np.flatnonzero(np.abs(diff) > 1e-9)
    assert moved.tolist() == [split_pos - 1]
    assert abs(diff[split_pos - 1] - log_ratio) < 1e-9


def test_ground_truth_records_split():
    clean = _clean()
    res = MissedSplitInjector(log_ratio=math.log(0.5)).inject(clean, np.random.default_rng(2))
    # One split per ticker by default.
    assert res.ground_truth.height == 2
    assert set(res.ground_truth["defect_type"].to_list()) == {"missed_split"}


def test_determinism():
    clean = _clean()
    a = MissedSplitInjector(log_ratio=-0.2).inject(clean, np.random.default_rng(5))
    b = MissedSplitInjector(log_ratio=-0.2).inject(clean, np.random.default_rng(5))
    assert a.corrupted.equals(b.corrupted)
    assert a.ground_truth.equals(b.ground_truth)


def test_ohlc_remains_valid():
    clean = _clean()
    res = MissedSplitInjector(log_ratio=-0.3).inject(clean, np.random.default_rng(9))
    c = res.corrupted
    assert c.filter(pl.col("high") < pl.col("low")).height == 0
    assert c.filter(pl.col("high") < pl.col("close")).height == 0
    assert c.filter(pl.col("low") > pl.col("close")).height == 0


def test_no_global_rng_mutation():
    clean = _clean()
    np.random.seed(1)
    before = np.random.get_state()
    MissedSplitInjector(log_ratio=-0.2).inject(clean, np.random.default_rng(3))
    after = np.random.get_state()
    assert before[0] == after[0]
    assert np.array_equal(before[1], after[1])
