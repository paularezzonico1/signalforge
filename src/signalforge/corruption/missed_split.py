"""Missed-split-adjustment injector.

A stock splits N:1 and the vendor fails to back-adjust the series, leaving a cliff:
every bar from the split date onward sits at the wrong level relative to the bars
before it. We model this by scaling all OHLC fields from a chosen date onward by a
fixed factor exp(log_ratio). Because the entire tail is scaled uniformly, every
return *within* the tail is unchanged; only the single return on the split date is
shifted, by exactly log_ratio. That gives one clean, localizable discontinuity per
injected split, with no reversal echo, which is why precision and recall against
this defect mean what they appear to mean.

The magnitude (log_ratio) is the subtlety knob. A 2:1 split (log 0.5) is a massive,
trivially detectable drop; a 5 percent pseudo-split sits inside the daily noise of a
volatile asset and is genuinely hard to catch. Sweeping it is how we trace a
detection sensitivity curve.
"""

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np
import polars as pl

from .base import GROUND_TRUTH_SCHEMA, CorruptionResult, Injector


class MissedSplitInjector(Injector):
    """Introduce one or more unadjusted split cliffs per ticker."""

    defect_type: ClassVar[str] = "missed_split"

    def __init__(self, log_ratio: float, splits_per_ticker: int = 1) -> None:
        # log_ratio is the one-bar log return the cliff introduces. Negative is a
        # price drop (the usual forward split); the sign is the caller's to choose.
        if splits_per_ticker < 1:
            raise ValueError("splits_per_ticker must be >= 1")
        self.log_ratio = log_ratio
        self.splits_per_ticker = splits_per_ticker

    def inject(self, df: pl.DataFrame, rng: np.random.Generator) -> CorruptionResult:
        self._require_ohlc(df)
        df = df.sort(["ticker", "date"])
        factor = math.exp(self.log_ratio)

        out_parts: list[pl.DataFrame] = []
        gt_rows: list[tuple] = []

        for part in df.partition_by("ticker", maintain_order=True):
            ticker = part["ticker"][0]
            n = part.height
            o = part["open"].to_numpy().copy()
            h = part["high"].to_numpy().copy()
            low = part["low"].to_numpy().copy()
            c = part["close"].to_numpy().copy()
            dates = part["date"].to_list()

            # Never the first bar: the cliff is a return, which needs a prior bar.
            if n > 1:
                k = min(self.splits_per_ticker, n - 1)
                idxs = sorted(rng.choice(np.arange(1, n), size=k, replace=False).tolist())
                for j in idxs:
                    orig_close = float(c[j])
                    # Scale the whole tail uniformly so intra-tail returns are
                    # untouched and only the return at j moves.
                    o[j:] *= factor
                    h[j:] *= factor
                    low[j:] *= factor
                    c[j:] *= factor
                    gt_rows.append((ticker, dates[j], self.defect_type, orig_close, float(c[j])))

            out_parts.append(
                part.with_columns(
                    pl.Series("open", o),
                    pl.Series("high", h),
                    pl.Series("low", low),
                    pl.Series("close", c),
                )
            )

        corrupted = pl.concat(out_parts) if out_parts else df
        ground_truth = (
            pl.DataFrame(gt_rows, schema=GROUND_TRUTH_SCHEMA, orient="row")
            if gt_rows
            else self._empty_ground_truth()
        )
        return CorruptionResult(
            corrupted=corrupted,
            ground_truth=ground_truth,
            defect_type=self.defect_type,
            params={"log_ratio": self.log_ratio, "splits_per_ticker": self.splits_per_ticker},
        )
