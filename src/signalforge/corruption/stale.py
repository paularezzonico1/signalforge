"""Stale-print injector.

A stale print is the classic vendor defect: the feed repeats the last bar it
received instead of the true new bar, so the price flatlines for one or more
sessions. We model it by carrying the last good OHLC bar forward across each
selected session. A run of consecutive stale sessions therefore all show the same
(last good) bar, which is exactly how a frozen feed looks downstream, and which is
a defect a deterministic detector can later be scored against.

The injection is per ticker and strictly chronological, and the first bar of each
ticker is never made stale because there is no prior bar to carry forward.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import polars as pl

from .base import GROUND_TRUTH_SCHEMA, CorruptionResult, Injector


class StalePriceInjector(Injector):
    """Freeze selected bars to the most recent good bar (a stale/flat print)."""

    defect_type: ClassVar[str] = "stale_price"

    def __init__(self, intensity: float) -> None:
        # intensity is the per-bar probability of a stale print. It is a rate, not
        # an exact count, so the realized number of defects varies with the draw.
        # Ground truth records what actually happened, so this is not a problem.
        if not 0.0 <= intensity <= 1.0:
            raise ValueError(f"intensity must be in [0, 1], got {intensity}")
        self.intensity = intensity

    def inject(self, df: pl.DataFrame, rng: np.random.Generator) -> CorruptionResult:
        self._require_ohlc(df)
        # Sort so "previous bar" is well defined per ticker. We rebuild in this same
        # order, which is also the order evaluation compares in.
        df = df.sort(["ticker", "date"])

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

            stale = rng.random(n) < self.intensity
            if n > 0:
                stale[0] = False  # no prior bar to carry forward

            last_good = 0
            for i in range(n):
                if stale[i]:
                    orig_close = float(c[i])
                    o[i], h[i] = o[last_good], h[last_good]
                    low[i], c[i] = low[last_good], c[last_good]
                    gt_rows.append((ticker, dates[i], self.defect_type, orig_close, float(c[i])))
                else:
                    last_good = i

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
            params={"intensity": self.intensity},
        )
