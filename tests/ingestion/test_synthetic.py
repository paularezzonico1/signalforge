"""Tests for the synthetic OHLCV fixture generator.

The headline test is window position-independence (trap #2): it is the property
that makes the generator usable as a reproducible baseline for incremental
ingestion. The rest pin determinism, OHLC validity, and the promise that global
random state is never touched.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from signalforge.ingestion import SyntheticConfig, SyntheticOHLCVGenerator
from signalforge.storage import Layer, ParquetStore


def _gen(seed: int = 7) -> SyntheticOHLCVGenerator:
    return SyntheticOHLCVGenerator(SyntheticConfig(seed=seed))


def test_window_position_independence():
    """An incremental pull equals the matching slice of a full pull.

    This is the whole point: a day's bar is a pure function of the day, not of
    where the requested window started.
    """

    g = _gen()
    full = g.generate("AAA", date(2020, 1, 1), date(2020, 12, 31))
    incremental = g.generate("AAA", date(2020, 6, 1), date(2020, 12, 31))
    sliced = full.filter(pl.col("date") >= date(2020, 6, 1))
    assert incremental.equals(sliced)


def test_determinism_same_inputs():
    a = _gen().generate("MSFT", date(2021, 1, 1), date(2021, 3, 31))
    b = _gen().generate("MSFT", date(2021, 1, 1), date(2021, 3, 31))
    assert a.equals(b)


def test_no_global_rng_mutation():
    """Generation must not advance or reseed the global numpy RNG."""

    np.random.seed(12345)
    before = np.random.get_state()
    _gen().generate("GOOG", date(2019, 1, 1), date(2019, 6, 30))
    after = np.random.get_state()
    # state tuple: (name, key_array, pos, has_gauss, cached_gauss)
    assert before[0] == after[0]
    assert np.array_equal(before[1], after[1])
    assert before[2] == after[2]


def test_ohlc_validity():
    df = _gen().generate("XYZ", date(2018, 1, 1), date(2022, 12, 31))
    assert df.height > 1000  # ~5 years of weekdays
    assert df.filter(pl.col("low") > pl.col("open")).height == 0
    assert df.filter(pl.col("low") > pl.col("close")).height == 0
    assert df.filter(pl.col("high") < pl.col("open")).height == 0
    assert df.filter(pl.col("high") < pl.col("close")).height == 0
    assert df.filter(pl.col("high") < pl.col("low")).height == 0
    assert df.filter(pl.col("volume") < 1).height == 0
    assert df.filter(pl.col("close") <= 0).height == 0


def test_seed_sensitivity():
    a = _gen(seed=1).generate("AAA", date(2020, 1, 1), date(2020, 6, 30))
    b = _gen(seed=2).generate("AAA", date(2020, 1, 1), date(2020, 6, 30))
    assert not a["close"].equals(b["close"])


def test_ticker_independence():
    g = _gen()
    a = g.generate("AAA", date(2020, 1, 1), date(2020, 6, 30))
    b = g.generate("BBB", date(2020, 1, 1), date(2020, 6, 30))
    # Different per-ticker paths, same length/dates.
    assert a["date"].equals(b["date"])
    assert not a["close"].equals(b["close"])


def test_generate_many_sorted_and_complete():
    g = _gen()
    df = g.generate_many(["AAA", "BBB", "CCC"], date(2020, 1, 1), date(2020, 2, 29))
    assert df["ticker"].unique().sort().to_list() == ["AAA", "BBB", "CCC"]
    # Sorted by (ticker, date).
    assert df.equals(df.sort(["ticker", "date"]))


def test_momentum_plants_autocorrelation():
    """phi > 0 induces positive lag-1 return autocorrelation; phi == 0 does not."""

    def lag1_ac(phi: float) -> float:
        g = SyntheticOHLCVGenerator(SyntheticConfig(seed=5, momentum_phi=phi))
        df = g.generate("AAA", date(2015, 1, 2), date(2024, 12, 31))
        r = np.diff(np.log(df["close"].to_numpy()))
        return float(np.corrcoef(r[:-1], r[1:])[0, 1])

    assert abs(lag1_ac(0.0)) < 0.05
    assert lag1_ac(0.2) > 0.12  # planted momentum shows up as serial correlation


def test_momentum_preserves_window_independence():
    g = SyntheticOHLCVGenerator(SyntheticConfig(seed=9, momentum_phi=0.3))
    full = g.generate("AAA", date(2020, 1, 1), date(2020, 12, 31))
    incremental = g.generate("AAA", date(2020, 6, 1), date(2020, 12, 31))
    sliced = full.filter(pl.col("date") >= date(2020, 6, 1))
    assert incremental.equals(sliced)


def test_momentum_determinism():
    def gen(g):
        return g.generate("MSFT", date(2019, 1, 1), date(2020, 1, 1))

    a = SyntheticOHLCVGenerator(SyntheticConfig(seed=3, momentum_phi=0.25))
    b = SyntheticOHLCVGenerator(SyntheticConfig(seed=3, momentum_phi=0.25))
    assert gen(a).equals(gen(b))


def test_invalid_momentum_phi_raises():
    with pytest.raises(ValueError):
        SyntheticConfig(seed=1, momentum_phi=1.5)


def test_storage_roundtrip(tmp_path):
    """Generated fixtures flow through the Milestone 1 store unchanged."""

    g = _gen()
    df = g.generate("AAA", date(2020, 1, 1), date(2020, 3, 31))
    store = ParquetStore(tmp_path)
    store.write(df, layer=Layer.RAW, dataset="prices", provider="synthetic")
    out = store.read(Layer.RAW, dataset="prices").sort("date")
    assert out.equals(df.sort("date"))
