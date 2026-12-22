"""Tests for the deterministic stale-print detector.

Two guarantees matter most: the detector flags exactly the structurally stale
bars (no false positives on clean, continuous data), and it obeys no-look-ahead
(a row's verdict cannot depend on future rows).
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from signalforge.corruption import StalePriceInjector
from signalforge.ingestion import SyntheticConfig, SyntheticOHLCVGenerator
from signalforge.validation import StaleDetector


def _clean(
    tickers=("AAA",), seed=7, start=date(2020, 1, 1), end=date(2021, 12, 31)
) -> pl.DataFrame:
    g = SyntheticOHLCVGenerator(SyntheticConfig(seed=seed))
    return g.generate_many(list(tickers), start, end)


def test_no_false_positives_on_clean_data():
    """Continuous synthetic bars never repeat, so nothing should be flagged."""

    anomalies = StaleDetector().detect(_clean(tickers=("AAA", "BBB", "CCC")))
    assert anomalies.height == 0


def test_flags_injected_stale_bars():
    clean = _clean()
    res = StalePriceInjector(intensity=0.1).inject(clean, np.random.default_rng(1))
    anomalies = StaleDetector().detect(res.corrupted)
    flagged = set(zip(anomalies["ticker"].to_list(), anomalies["date"].to_list(), strict=True))
    truth = set(zip(res.ground_truth["ticker"].to_list(),
                    res.ground_truth["date"].to_list(), strict=True))
    assert flagged == truth


def test_severity_escalates_with_run_length():
    anomalies = StaleDetector().detect(_build_run(run_len=6))
    sev = anomalies.sort("date")["severity"].to_list()
    # First flagged bar is a run of 1 (medium), growing to critical by the 5th.
    assert sev[0] == "medium"
    assert sev[-1] == "critical"


def test_no_lookahead_prefix_invariance():
    """Detection on a prefix equals detection on the full series up to that point.

    If any verdict used future data, truncating the series would change an earlier
    verdict and this would fail.
    """

    clean = _clean(tickers=("AAA",))
    corr = StalePriceInjector(intensity=0.2).inject(clean, np.random.default_rng(4)).corrupted
    corr = corr.sort("date")
    det = StaleDetector()
    full = det.detect(corr)
    full_dates = full["date"].to_list()

    for k in (40, 120, 300, corr.height):
        prefix = corr.head(k)
        cutoff = prefix["date"][-1]
        prefix_dates = sorted(det.detect(prefix)["date"].to_list())
        expected = sorted(d for d in full_dates if d <= cutoff)
        assert prefix_dates == expected


def _build_run(run_len: int) -> pl.DataFrame:
    """Hand-built frame: a clean series with one explicit stale run."""

    g = SyntheticOHLCVGenerator(SyntheticConfig(seed=1))
    df = g.generate("AAA", date(2020, 1, 1), date(2020, 4, 30)).sort("date")
    o = df["open"].to_numpy().copy()
    h = df["high"].to_numpy().copy()
    low = df["low"].to_numpy().copy()
    c = df["close"].to_numpy().copy()
    start = 10
    for i in range(start, start + run_len):
        o[i], h[i], low[i], c[i] = o[start - 1], h[start - 1], low[start - 1], c[start - 1]
    return df.with_columns(
        pl.Series("open", o), pl.Series("high", h), pl.Series("low", low), pl.Series("close", c)
    )
