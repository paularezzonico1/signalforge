"""Rolling robust-MAD return detector.

Flags bars whose log return is a robust-z outlier relative to the asset's own
recent return distribution. Three design choices carry the project's correctness
rules:

1. Robust, not mean/std. The center is the trailing median and the scale is the
   trailing MAD (scaled by 1.4826 to match a normal's sigma). A single bad bar
   should not inflate the very statistic used to judge it, which a mean and
   standard deviation would allow.

2. Per asset, not global. Statistics are computed within each ticker, so "normal"
   is the asset's own behavior. A move that is routine for a volatile name and
   alarming for a quiet one is scored on each name's own scale, which is exactly
   what rule 4 of the project demands.

3. Strictly causal. The window for judging return t covers returns t-W .. t-1 and
   never includes t itself or anything after it. There is a warm-up period of W
   returns during which no bar can be flagged, because estimating normal from the
   future is forbidden and there is not yet enough past. The prefix-invariance
   test enforces this.

A degenerate window (MAD of zero, e.g. during a frozen run) disables the z-test for
that bar rather than dividing by zero: a zero-scale window cannot express how
unusual anything is, and frozen runs are the stale detector's job anyway.
"""

from __future__ import annotations

import json
from typing import ClassVar

import numpy as np
import polars as pl

from .base import ANOMALY_SCHEMA, Detector, Severity

_MAD_TO_SIGMA = 1.4826  # makes MAD a consistent estimator of sigma under normality
_EPS = 1e-12


class RollingMadReturnDetector(Detector):
    name: ClassVar[str] = "rolling_mad_return"

    def __init__(self, window: int = 60, threshold: float = 5.0) -> None:
        if window < 2:
            raise ValueError("window must be >= 2")
        if threshold <= 0:
            raise ValueError("threshold must be > 0")
        self.window = window
        self.threshold = threshold

    def detect(self, df: pl.DataFrame) -> pl.DataFrame:
        self._require_ohlc(df)
        df = df.sort(["ticker", "date"])
        w = self.window

        out: list[pl.DataFrame] = []
        for part in df.partition_by("ticker", maintain_order=True):
            ticker = part["ticker"][0]
            c = part["close"].to_numpy()
            dates = part["date"].to_list()
            n = len(c)
            if n < w + 2:
                continue  # not enough history to clear the warm-up for any bar

            logret = np.empty(n)
            logret[0] = np.nan
            logret[1:] = np.log(c[1:] / c[:-1])

            rows = []
            # First judgeable bar is w+1: its window is returns [1 .. w], all valid.
            for t in range(w + 1, n):
                past = logret[t - w:t]  # returns t-w .. t-1, strictly before t
                center = float(np.median(past))
                mad = float(np.median(np.abs(past - center))) * _MAD_TO_SIGMA
                if mad <= _EPS:
                    continue  # degenerate scale: cannot judge this bar
                z = (logret[t] - center) / mad
                if abs(z) <= self.threshold:
                    continue
                severity = (
                    Severity.CRITICAL if abs(z) > 2 * self.threshold
                    else Severity.HIGH if abs(z) > 1.4 * self.threshold
                    else Severity.MEDIUM
                )
                evidence = json.dumps(
                    {
                        "log_return": float(logret[t]),
                        "robust_z": float(z),
                        "trailing_center": center,
                        "trailing_scale": mad,
                        "window": w,
                    }
                )
                rows.append((ticker, dates[t], self.name, str(severity), evidence, _REMEDIATION))

            if rows:
                out.append(pl.DataFrame(rows, schema=ANOMALY_SCHEMA, orient="row"))

        return pl.concat(out) if out else self._empty()


_REMEDIATION = (
    "verify against a corporate-actions table and a second vendor; if a real split "
    "or dividend, back-adjust from the actions table with an as_of cutoff; if a bad "
    "print, correct or drop with a logged decision"
)
