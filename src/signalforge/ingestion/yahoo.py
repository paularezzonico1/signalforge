"""Yahoo Finance daily OHLCV adapter.

Yahoo's `v8/finance/chart` endpoint returns daily bars as JSON and needs no API
key, which makes it the project's working source of real equities data after the
free Stooq CSV endpoint fell behind a JavaScript anti-bot wall (see
reports/findings_real_data_access.md). Three honesty points are baked in:

1. It is an unofficial, undocumented endpoint. It can rate-limit or change shape
   without notice, so every response is verified by payload, not status: we confirm
   it parses as JSON, that the returned symbol matches what we asked for, and that
   the OHLC arrays are present and aligned, before trusting a single number. This is
   the same status-is-not-data discipline the whole project is built around.

2. Yahoo's `quote` open/high/low/close are split-adjusted but not dividend-adjusted
   (a separate `adjclose` series adjusts for both). We store the `quote` OHLC plus
   raw volume as the vendor's primary price view, which is what the normalized OHLCV
   contract carries. We never pretend it is point-in-time correct: like any
   vendor-adjusted series it is retroactively revised by later corporate actions, and
   reconstructing a true as_of adjustment needs an actions table this endpoint does
   not hand us.

3. Each daily timestamp is the session's opening instant in UTC. We shift it by the
   exchange's gmt offset before taking the calendar date, so a bar lands on its
   local trading day rather than drifting a day in either direction.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import polars as pl
import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .providers import OHLCV_SCHEMA, ProviderAdapter, RateLimiter

# Transient network failures are worth retrying; an HTTP 4xx (e.g. an unknown
# symbol is 404) or a malformed body will not fix itself on retry, so those are
# surfaced immediately instead.
_RETRYABLE = (requests.ConnectionError, requests.Timeout)

_BASE_URL = "https://query1.finance.yahoo.com/v8/finance/chart/"

# Yahoo refuses a request with no browser-like User-Agent (HTTP 429). This one is
# deliberately generic and carries no user or project identity: nothing about the
# person running this is sent to the vendor.
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SignalForge/0.1; research)"}


class YahooError(RuntimeError):
    """Raised when Yahoo returns no usable data for a symbol."""


class YahooAdapter(ProviderAdapter):
    name = "yahoo"

    def __init__(self, *, min_interval_s: float = 1.0, timeout_s: float = 15.0) -> None:
        # A one-second default spacing is deliberately polite to a free endpoint.
        self._limiter = RateLimiter(min_interval_s)
        self._timeout_s = timeout_s

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, max=8),
        retry=retry_if_exception_type(_RETRYABLE),
        reraise=True,
    )
    def _get(self, symbol: str, params: dict) -> str:
        """Fetch raw JSON text. Isolated and overridable so tests run offline."""

        self._limiter.wait()
        resp = requests.get(
            _BASE_URL + symbol, params=params, headers=_HEADERS, timeout=self._timeout_s
        )
        resp.raise_for_status()
        return resp.text

    def fetch(self, symbol: str, start: date, end: date) -> pl.DataFrame:
        # period2 is exclusive at Yahoo, so push it one day past `end` to include it.
        params = {
            "period1": _epoch(start),
            "period2": _epoch(end + timedelta(days=1)),
            "interval": "1d",
            "events": "div,split",
        }
        try:
            text = self._get(symbol, params)
        except requests.HTTPError as exc:
            # A 4xx/5xx is a provider-side refusal (an unknown symbol is a 404), not
            # our bug: surface it as a YahooError so callers handle one error type.
            raise YahooError(f"HTTP error fetching {symbol!r}: {exc}") from exc
        return self._parse(text, symbol, start, end)

    @staticmethod
    def _parse(text: str, symbol: str, start: date, end: date) -> pl.DataFrame:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            # A 200 carrying HTML (a block or challenge page) is not data. Trusting
            # it and parsing would be the status-not-payload trap, so fail loudly.
            raise YahooError(
                f"{symbol!r}: Yahoo returned a non-JSON body ({text[:80]!r})"
            ) from exc

        chart = payload.get("chart") or {}
        if chart.get("error"):
            raise YahooError(f"{symbol!r}: Yahoo error {chart['error']}")
        results = chart.get("result") or []
        if not results:
            raise YahooError(f"{symbol!r}: Yahoo returned no result block")
        res = results[0]

        # The vendor must confirm it answered for the symbol we asked for; a mismatch
        # means a silent redirect or a stale cache and must not be ingested.
        returned = (res.get("meta") or {}).get("symbol", "")
        if returned.upper() != symbol.upper():
            raise YahooError(f"asked for {symbol!r} but Yahoo returned {returned!r}")

        timestamps = res.get("timestamp")
        quote = ((res.get("indicators") or {}).get("quote") or [{}])[0]
        if not timestamps or not quote.get("close"):
            raise YahooError(f"no usable data for {symbol!r} in {start}..{end}")

        gmt_offset = (res.get("meta") or {}).get("gmtoffset", 0)
        dates = [_session_date(ts, gmt_offset) for ts in timestamps]

        frame = pl.DataFrame(
            {
                "date": dates,
                "ticker": [symbol] * len(dates),
                "open": quote.get("open"),
                "high": quote.get("high"),
                "low": quote.get("low"),
                "close": quote.get("close"),
                "volume": quote.get("volume"),
            }
        )
        return (
            frame
            # Yahoo returns null for holidays, halts and any partial trailing bar;
            # a row missing any OHLC or volume is dropped rather than coerced.
            .drop_nulls(["open", "high", "low", "close", "volume"])
            .select(
                pl.col("date").cast(pl.Date),
                pl.col("ticker"),
                pl.col("open").cast(pl.Float64),
                pl.col("high").cast(pl.Float64),
                pl.col("low").cast(pl.Float64),
                pl.col("close").cast(pl.Float64),
                pl.col("volume").cast(pl.Int64),
            )
            .filter((pl.col("date") >= start) & (pl.col("date") <= end))
            .unique(subset=["date"], keep="last")
            .sort("date")
            .cast(OHLCV_SCHEMA)
        )


def _epoch(d: date) -> int:
    """Midnight-UTC epoch seconds for a calendar date (Yahoo period bounds)."""

    return int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp())


def _session_date(ts: int, gmt_offset: int) -> date:
    """Local trading-session date for a UTC bar timestamp.

    The timestamp is the session open in UTC; adding the exchange's gmt offset and
    reading the UTC date pins the bar to the exchange's local calendar day.
    """

    return datetime.fromtimestamp(ts + gmt_offset, tz=UTC).date()
