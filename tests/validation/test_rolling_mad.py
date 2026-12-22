"""Tests for the rolling robust-MAD return detector.

The guarantees under test: it catches a large injected split, it almost never
fires on clean data at the default threshold, its sense of "normal" is per asset,
it obeys no-look-ahead, it respects the warm-up, and it never divides by a zero
scale.
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import polars as pl

from signalforge.corruption import MissedSplitInjector
from signalforge.ingestion import SyntheticConfig, SyntheticOHLCVGenerator
from signalforge.validation import RollingMadReturnDetector


def _gen(seed=7, vol=None) -> SyntheticOHLCVGenerator:
    kwargs = {}
    if vol is not None:
        kwargs["annual_vol_range"] = vol
    return SyntheticOHLCVGenerator(SyntheticConfig(seed=seed, **kwargs))


def test_catches_large_split():
    clean = _gen().generate("AAA", date(2018, 1, 1), date(2022, 12, 31))
    res = MissedSplitInjector(log_ratio=math.log(0.5)).inject(clean, np.random.default_rng(1))
    hits = RollingMadReturnDetector().detect(res.corrupted)
    flagged = set(hits["date"].to_list())
    assert res.ground_truth["date"][0] in flagged


def test_low_false_positive_rate_on_clean_data():
    clean = _gen().generate_many(["AAA", "BBB", "CCC", "DDD"], date(2015, 1, 1), date(2023, 12, 31))
    hits = RollingMadReturnDetector(threshold=5.0).detect(clean)
    fpr = hits.height / clean.height
    # A robust z above 5 should be rare on clean data. Pin a loose but real bound.
    assert fpr < 0.01


def test_normal_is_estimated_per_asset():
    """The same absolute cliff is a bigger robust-z for a quiet asset than a wild one."""

    low = _gen(vol=(0.10, 0.11)).generate("Q", date(2018, 1, 1), date(2022, 12, 31))
    high = _gen(vol=(0.58, 0.60)).generate("W", date(2018, 1, 1), date(2022, 12, 31))

    det = RollingMadReturnDetector()

    def _z_at_split(frame):
        res = MissedSplitInjector(log_ratio=-0.06).inject(frame, np.random.default_rng(42))
        hits = det.detect(res.corrupted)
        split = res.ground_truth["date"][0]
        row = hits.filter(pl.col("date") == split)
        if row.height == 0:
            return 0.0, split, res
        import json

        return abs(json.loads(row["evidence"][0])["robust_z"]), split, res

    z_low, _, _ = _z_at_split(low)
    z_high, _, _ = _z_at_split(high)
    # Identical 6 percent cliff: far more standardized deviation for the quiet name.
    assert z_low > z_high


def test_no_lookahead_prefix_invariance():
    clean = _gen().generate("AAA", date(2017, 1, 1), date(2022, 12, 31))
    corr = MissedSplitInjector(log_ratio=-0.4).inject(clean, np.random.default_rng(3)).corrupted
    corr = corr.sort("date")
    det = RollingMadReturnDetector(window=40)
    full_dates = det.detect(corr)["date"].to_list()
    for k in (120, 300, 700, corr.height):
        prefix = corr.head(k)
        cutoff = prefix["date"][-1]
        prefix_dates = sorted(det.detect(prefix)["date"].to_list())
        expected = sorted(d for d in full_dates if d <= cutoff)
        assert prefix_dates == expected


def test_warmup_bars_never_flagged():
    """A huge cliff inside the warm-up window cannot be flagged: no history yet."""

    clean = _gen().generate("AAA", date(2020, 1, 1), date(2021, 12, 31)).sort("date")
    c = clean["close"].to_numpy().copy()
    # Put a massive cliff at bar 5, well inside a window-60 warm-up.
    c[5:] *= 0.3
    frame = clean.with_columns(pl.Series("close", c), pl.Series("high", c * 1.01),
                               pl.Series("low", c * 0.99), pl.Series("open", c))
    hits = RollingMadReturnDetector(window=60).detect(frame)
    early = clean["date"][5]
    assert early not in set(hits["date"].to_list())


def test_degenerate_scale_does_not_crash_or_flag():
    """A flat (zero-MAD) trailing window disables the z-test instead of dividing by zero."""

    clean = _gen().generate("AAA", date(2020, 1, 1), date(2021, 12, 31)).sort("date")
    c = clean["close"].to_numpy().copy()
    c[:120] = 100.0  # flat segment => zero return variance in the trailing window
    frame = clean.with_columns(pl.Series("close", c), pl.Series("high", c),
                               pl.Series("low", c), pl.Series("open", c))
    # Must not raise; the flat region yields no flags.
    hits = RollingMadReturnDetector(window=60).detect(frame)
    flat_dates = set(clean["date"].to_list()[:120])
    assert flat_dates.isdisjoint(set(hits["date"].to_list()))
