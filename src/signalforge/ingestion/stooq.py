"""Stooq daily OHLCV adapter.

Stooq serves a full-history daily CSV per symbol at a stable URL and needs no API
key, which is why it is the default free source here. Two honesty points are baked
in:

1. Stooq has no incremental endpoint: every request returns the whole history. We
   cannot avoid re-fetching, so "never re-fetch what is on disk" is enforced one
   level up, in the ingestor, which writes only rows newer than what RAW already
   holds. This adapter just normalizes whatever it is given.

2. Stooq's close is already split and dividend adjusted, and that adjusted series is
   retroactively revised by every later corporate action. So this is a vendor's
   current adjusted view, not what a backtest running live in the past could have
   seen. We store it as the vendor sent it and never pretend it is point-in-time
   correct; reconstructing a true as_of adjustment needs an actions table Stooq does
   not provide.
"""

from __future__ import annotations

import io
from datetime import date

import polars as pl
import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .providers import OHLCV_SCHEMA, ProviderAdapter, RateLimiter

# Transient network failures are worth retrying; an HTTP 4xx or a bot-challenge page
# will not fix itself on retry, so those are surfaced immediately instead.
_RETRYABLE = (requests.ConnectionError, requests.Timeout)

_BASE_URL = "https://stooq.com/q/d/l/"


class StooqError(RuntimeError):
    """Raised when Stooq returns no usable data for a symbol."""


class StooqAdapter(ProviderAdapter):
    name = "stooq"

    def __init__(self, *, min_interval_s: float = 1.0, timeout_s: float = 15.0) -> None:
        # A one-second default spacing is deliberately polite to a free service.
        self._limiter = RateLimiter(min_interval_s)
        self._timeout_s = timeout_s

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, max=8),
        retry=retry_if_exception_type(_RETRYABLE),
        reraise=True,
    )
    def _get(self, url: str, params: dict) -> str:
        """Fetch raw CSV text. Isolated and overridable so tests run offline."""

        self._limiter.wait()
        resp = requests.get(url, params=params, timeout=self._timeout_s)
        resp.raise_for_status()
        return resp.text

    def fetch(self, symbol: str, start: date, end: date) -> pl.DataFrame:
        try:
            text = self._get(_BASE_URL, {"s": symbol, "i": "d"})
        except requests.HTTPError as exc:
            # A 4xx/5xx is a provider-side refusal, not our bug: surface it as a
            # StooqError so callers handle one error type.
            raise StooqError(f"HTTP error fetching {symbol!r}: {exc}") from exc
        return self._parse(text, symbol, start, end)

    @staticmethod
    def _parse(text: str, symbol: str, start: date, end: date) -> pl.DataFrame:
        stripped = text.strip()
        # Stooq can answer with HTTP 200 but a non-CSV body: an unknown symbol
        # yields "No data", and an anti-bot wall yields an HTML JavaScript
        # proof-of-work challenge. Trusting the 200 and parsing either as data would
        # be the exact status-code-not-payload trap this project is built to catch,
        # so we verify the body is a CSV with the expected header and fail loudly.
        first_line = stripped.splitlines()[0] if stripped else ""
        if "<html" in stripped[:200].lower() or "requires javascript" in stripped.lower():
            raise StooqError(
                f"{symbol!r}: Stooq returned an anti-bot challenge page, not CSV "
                "(a JavaScript proof-of-work wall); a plain HTTP client cannot pass it"
            )
        if not stripped or "Date,Open" not in first_line:
            raise StooqError(f"no usable data for {symbol!r}: {stripped[:80]!r}")

        raw = pl.read_csv(io.StringIO(text), try_parse_dates=True)
        rename = {c: c.lower() for c in raw.columns}
        raw = raw.rename(rename)
        missing = {"date", "open", "high", "low", "close", "volume"} - set(raw.columns)
        if missing:
            raise StooqError(f"{symbol!r} missing columns {sorted(missing)}")

        return (
            raw.select(
                pl.col("date").cast(pl.Date),
                pl.lit(symbol).alias("ticker"),
                pl.col("open").cast(pl.Float64),
                pl.col("high").cast(pl.Float64),
                pl.col("low").cast(pl.Float64),
                pl.col("close").cast(pl.Float64),
                pl.col("volume").cast(pl.Int64),
            )
            .filter((pl.col("date") >= start) & (pl.col("date") <= end))
            .sort("date")
            .cast(OHLCV_SCHEMA)
        )
