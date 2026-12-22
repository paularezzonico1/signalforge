"""Tests for the stale-print injector.

The load-bearing test is ground-truth exactness: the rows that actually changed
must equal the rows the injector claims it changed. Everything downstream (every
precision/recall number this project will report) depends on that equality.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from signalforge.corruption import StalePriceInjector
from signalforge.ingestion import SyntheticConfig, SyntheticOHLCVGenerator


def _clean(tickers=("AAA", "BBB"), seed=7) -> pl.DataFrame:
    g = SyntheticOHLCVGenerator(SyntheticConfig(seed=seed))
    return g.generate_many(list(tickers), date(2020, 1, 1), date(2021, 12, 31))


def _changed_rows(clean: pl.DataFrame, corrupted: pl.DataFrame) -> pl.DataFrame:
    """Rows whose close differs after injection, keyed by (ticker, date)."""

    joined = clean.join(corrupted, on=["ticker", "date"], suffix="_corr")
    return joined.filter(pl.col("close") != pl.col("close_corr")).select(["ticker", "date"])


def test_ground_truth_marks_exactly_changed_rows():
    clean = _clean()
    rng = np.random.default_rng(1)
    res = StalePriceInjector(intensity=0.1).inject(clean, rng)

    changed = _changed_rows(clean, res.corrupted).sort(["ticker", "date"])
    claimed = res.ground_truth.select(["ticker", "date"]).sort(["ticker", "date"])
    assert changed.equals(claimed)
    # And every non-claimed row is byte-identical to the clean bar.
    gt_keys = set(
        zip(res.ground_truth["ticker"].to_list(), res.ground_truth["date"].to_list(), strict=True)
    )
    merged = clean.join(res.corrupted, on=["ticker", "date"], suffix="_corr")
    for row in merged.iter_rows(named=True):
        if (row["ticker"], row["date"]) not in gt_keys:
            assert row["open"] == row["open_corr"]
            assert row["high"] == row["high_corr"]
            assert row["low"] == row["low_corr"]
            assert row["close"] == row["close_corr"]


def test_determinism_same_generator_state():
    clean = _clean()
    a = StalePriceInjector(intensity=0.15).inject(clean, np.random.default_rng(99))
    b = StalePriceInjector(intensity=0.15).inject(clean, np.random.default_rng(99))
    assert a.corrupted.equals(b.corrupted)
    assert a.ground_truth.equals(b.ground_truth)


def test_zero_intensity_is_identity():
    clean = _clean()
    res = StalePriceInjector(intensity=0.0).inject(clean, np.random.default_rng(0))
    assert res.corrupted.sort(["ticker", "date"]).equals(clean.sort(["ticker", "date"]))
    assert res.ground_truth.height == 0


def test_stale_bar_equals_a_prior_bar():
    """Each stale bar carries a prior good bar forward: it must flatline to it."""

    clean = _clean(tickers=("AAA",))
    res = StalePriceInjector(intensity=0.3).inject(clean, np.random.default_rng(3))
    corr = res.corrupted.sort("date")
    closes = corr["close"].to_list()
    gt_dates = set(res.ground_truth["date"].to_list())
    dates = corr["date"].to_list()
    for i, d in enumerate(dates):
        if d in gt_dates:
            # A stale close repeats the immediately preceding emitted close.
            assert closes[i] == closes[i - 1] or closes[i] == pytest.approx(closes[i - 1])


def test_intensity_scales_defect_count():
    clean = _clean()
    low = StalePriceInjector(intensity=0.05).inject(clean, np.random.default_rng(5))
    high = StalePriceInjector(intensity=0.40).inject(clean, np.random.default_rng(5))
    assert high.ground_truth.height > low.ground_truth.height


def test_no_global_rng_mutation():
    clean = _clean()
    np.random.seed(2024)
    before = np.random.get_state()
    StalePriceInjector(intensity=0.2).inject(clean, np.random.default_rng(7))
    after = np.random.get_state()
    assert before[0] == after[0]
    assert np.array_equal(before[1], after[1])
    assert before[2] == after[2]


def test_first_bar_never_stale():
    clean = _clean(tickers=("AAA",))
    res = StalePriceInjector(intensity=1.0).inject(clean, np.random.default_rng(1))
    first_date = clean.sort("date")["date"][0]
    assert first_date not in set(res.ground_truth["date"].to_list())


def test_invalid_intensity_raises():
    with pytest.raises(ValueError):
        StalePriceInjector(intensity=1.5)
    with pytest.raises(ValueError):
        StalePriceInjector(intensity=-0.1)
