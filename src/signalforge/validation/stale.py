"""Deterministic stale-print detector.

A stale print flatlines the bar, so the structural signature is an OHLC bar
identical to the immediately preceding bar. We require all four price fields to
match, not just the close: a lone repeated close is far weaker evidence (it
happens on genuinely quiet sessions), whereas a fully identical bar is close to
unambiguous. This is a structural rule, so it is intentionally not volatility
based: it does not care how large the normal moves of the asset are, which keeps
it from the per-asset-threshold concerns that the statistical detectors must
handle.

The comparison uses pl.shift(1), which reaches strictly backward, so row t is
judged only against row t-1 and never against the future.
"""

from __future__ import annotations

import json
from typing import ClassVar

import numpy as np
import polars as pl

from .base import ANOMALY_SCHEMA, Detector, Severity

# A longer frozen run is stronger evidence of a real feed outage than a single
# repeated bar, so severity escalates with run length.
_HIGH_RUN = 3
_CRITICAL_RUN = 5

_PRICE_COLS = ("open", "high", "low", "close")
_REMEDIATION = (
    "do not forward-fill silently; quarantine the stale run, confirm against a "
    "second source, then drop or explicitly interpolate with a logged decision"
)


class StaleDetector(Detector):
    name: ClassVar[str] = "stale_price"

    def detect(self, df: pl.DataFrame) -> pl.DataFrame:
        self._require_ohlc(df)
        df = df.sort(["ticker", "date"])

        out: list[pl.DataFrame] = []
        for part in df.partition_by("ticker", maintain_order=True):
            ticker = part["ticker"][0]
            # equal_prev[t] is true when every price field equals the prior bar's.
            # shift(1) leaves the first row null, which compares false: a first bar
            # can never be judged stale, matching the injector's own invariant.
            equal_prev = part.select(
                [(pl.col(col) == pl.col(col).shift(1)).alias(col) for col in _PRICE_COLS]
            )
            flagged = np.logical_and.reduce([equal_prev[col].fill_null(False).to_numpy()
                                             for col in _PRICE_COLS])
            if not flagged.any():
                continue

            dates = part["date"].to_list()
            prev_close = part["close"].shift(1).to_list()
            run_len = self._running_run_length(flagged)

            rows = []
            for i in np.flatnonzero(flagged):
                length = int(run_len[i])
                severity = (
                    Severity.CRITICAL if length >= _CRITICAL_RUN
                    else Severity.HIGH if length >= _HIGH_RUN
                    else Severity.MEDIUM
                )
                evidence = json.dumps(
                    {
                        "repeated_fields": list(_PRICE_COLS),
                        "run_length": length,
                        "frozen_close": prev_close[i],
                    }
                )
                rows.append((ticker, dates[i], self.name, str(severity), evidence, _REMEDIATION))
            out.append(pl.DataFrame(rows, schema=ANOMALY_SCHEMA, orient="row"))

        return pl.concat(out) if out else self._empty()

    @staticmethod
    def _running_run_length(flagged: np.ndarray) -> np.ndarray:
        """Count of consecutive flagged bars ending at each index.

        Used only to grade severity; it reads backward over already-flagged bars,
        so it introduces no look-ahead.
        """

        out = np.zeros(len(flagged), dtype=np.int64)
        count = 0
        for i, f in enumerate(flagged):
            count = count + 1 if f else 0
            out[i] = count
        return out
