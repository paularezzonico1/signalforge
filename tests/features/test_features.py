"""Tests for the causal feature library."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from signalforge.features import add_features, add_log_return, feature_columns
from signalforge.ingestion import SyntheticConfig, SyntheticOHLCVGenerator


def _data(tickers=("AAA", "BBB"), phi=0.0):
    g = SyntheticOHLCVGenerator(SyntheticConfig(seed=7, momentum_phi=phi))
    return g.generate_many(list(tickers), date(2018, 1, 1), date(2021, 12, 31))


def test_features_do_not_look_ahead():
    """Each feature at date d is identical on a prefix ending at d and on the full series.

    If any feature used bar t's own close or anything later, truncating after d would
    change its value at an earlier date.
    """

    full = add_features(_data(tickers=("AAA",))).sort("date")
    cols = feature_columns()
    dates = full["date"].to_list()
    for k in (60, 150, 400, full.height):
        cutoff = dates[k - 1]
        prefix = add_features(
            _data(tickers=("AAA",)).sort("date").head(k)
        ).sort("date")
        a = full.filter(pl.col("date") <= cutoff).select(["date", *cols])
        b = prefix.select(["date", *cols])
        # Compare on overlapping dates; allow nulls to match as nulls.
        assert a.equals(b)


def test_no_cross_ticker_bleed():
    """A ticker's features must not depend on another ticker's rows."""

    both = add_features(_data(tickers=("AAA", "BBB"))).filter(pl.col("ticker") == "AAA")
    alone = add_features(_data(tickers=("AAA",)))
    cols = feature_columns()
    assert both.sort("date").select(["date", *cols]).equals(
        alone.sort("date").select(["date", *cols])
    )


def test_log_return_is_contemporaneous():
    df = add_log_return(_data(tickers=("AAA",))).sort("date")
    close = df["close"].to_numpy()
    r = df["log_return"].to_numpy()
    expected = np.log(close[1:] / close[:-1])
    assert np.allclose(r[1:], expected)
    assert np.isnan(r[0])  # first bar has no prior close


def test_momentum_feature_leads_target_under_planted_alpha():
    """With planted momentum, mom feature and the target return are positively related."""

    df = add_features(_data(tickers=tuple(f"T{i}" for i in range(20)), phi=0.2))
    sub = df.select(["mom_20", "log_return"]).drop_nulls()
    corr = np.corrcoef(sub["mom_20"].to_numpy(), sub["log_return"].to_numpy())[0, 1]
    assert corr > 0.0
