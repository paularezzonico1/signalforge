"""Tests for the detection scoring harness."""

from __future__ import annotations

import math
from datetime import date

import polars as pl

from signalforge.corruption import score_detections
from signalforge.corruption.base import GROUND_TRUTH_SCHEMA
from signalforge.validation.base import ANOMALY_SCHEMA


def _universe(n: int) -> pl.DataFrame:
    return pl.DataFrame(
        {"ticker": ["AAA"] * n, "date": [date(2020, 1, 1) + _d(i) for i in range(n)]}
    )


def _d(i: int):
    from datetime import timedelta

    return timedelta(days=i)


def _gt(idxs) -> pl.DataFrame:
    rows = [("AAA", date(2020, 1, 1) + _d(i), "stale_price", 1.0, 1.0) for i in idxs]
    return pl.DataFrame(rows, schema=GROUND_TRUTH_SCHEMA, orient="row")


def _det(idxs) -> pl.DataFrame:
    rows = [("AAA", date(2020, 1, 1) + _d(i), "stale_price", "high", "{}", "x") for i in idxs]
    return pl.DataFrame(rows, schema=ANOMALY_SCHEMA, orient="row")


def test_perfect_detection():
    s = score_detections(_gt([2, 5, 7]), _det([2, 5, 7]), _universe(10),
                         defect_type="stale_price", intensity=0.3)
    assert (s.tp, s.fp, s.fn) == (3, 0, 0)
    assert s.tn == 7
    assert s.precision == 1.0 and s.recall == 1.0 and s.f1 == 1.0
    assert s.false_positive_rate == 0.0


def test_mixed_confusion_matrix():
    # truth {2,5,7}; detections {2,5,9} -> tp {2,5}, fp {9}, fn {7}
    s = score_detections(_gt([2, 5, 7]), _det([2, 5, 9]), _universe(10),
                         defect_type="stale_price")
    assert (s.tp, s.fp, s.fn) == (2, 1, 1)
    assert s.tn == 10 - 2 - 1 - 1
    assert s.precision == 2 / 3
    assert s.recall == 2 / 3
    assert math.isclose(s.f1, 2 / 3)
    assert math.isclose(s.false_positive_rate, 1 / (1 + 6))


def test_no_detections_recall_zero_precision_nan():
    s = score_detections(_gt([2, 5]), _det([]), _universe(10), defect_type="stale_price")
    assert s.tp == 0 and s.fn == 2
    assert math.isnan(s.precision)  # nothing flagged: precision undefined, not 1.0
    assert s.recall == 0.0
    assert math.isnan(s.f1)
