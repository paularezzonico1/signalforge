"""Provider adapter interface with retry and rate limiting.

A provider adapter turns a vendor's wire format into our normalized OHLCV frame.
Keeping the HTTP fetch behind an overridable method means the parsing and the
incremental pipeline are testable offline, with no network in the test suite: a
test subclasses or monkeypatches the fetch to return canned bytes. Retry and rate
limiting live here so every adapter inherits polite, resilient network behavior
rather than reimplementing it.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from datetime import date

import polars as pl

# The normalized contract every adapter must return. Downstream code (storage,
# features, detectors) depends only on this, never on a vendor's columns.
OHLCV_SCHEMA: dict[str, pl.DataType] = {
    "date": pl.Date(),
    "ticker": pl.String(),
    "open": pl.Float64(),
    "high": pl.Float64(),
    "low": pl.Float64(),
    "close": pl.Float64(),
    "volume": pl.Int64(),
}


class RateLimiter:
    """Enforce a minimum interval between calls.

    Monotonic clock so a wall-clock adjustment cannot make it wait forever or not
    at all. A zero interval (the test default) disables waiting entirely.
    """

    def __init__(self, min_interval_s: float) -> None:
        self.min_interval_s = min_interval_s
        self._last: float | None = None

    def wait(self) -> None:
        if self.min_interval_s <= 0:
            return
        now = time.monotonic()
        if self._last is not None:
            elapsed = now - self._last
            if elapsed < self.min_interval_s:
                time.sleep(self.min_interval_s - elapsed)
        self._last = time.monotonic()


class ProviderAdapter(ABC):
    """Base class for vendor adapters."""

    name: str

    @abstractmethod
    def fetch(self, symbol: str, start: date, end: date) -> pl.DataFrame:
        """Return normalized OHLCV (OHLCV_SCHEMA) for symbol within [start, end]."""
