"""Offline tests for the Stooq adapter and incremental ingestor.

No network: the adapter's HTTP fetch is monkeypatched to return canned CSV, and the
pipeline is driven by a fake adapter. This keeps the suite deterministic and fast,
and means a CI box with no internet still runs it.
"""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from signalforge.ingestion import IncrementalIngestor, StooqAdapter, StooqError
from signalforge.ingestion.providers import OHLCV_SCHEMA, ProviderAdapter
from signalforge.storage import Layer, ParquetStore

_CSV = """Date,Open,High,Low,Close,Volume
2024-01-02,100.0,101.0,99.0,100.5,1000
2024-01-03,100.5,102.0,100.0,101.5,1200
2024-01-04,101.5,103.0,101.0,102.5,900
"""


def test_stooq_parse_normalizes_schema(monkeypatch):
    adapter = StooqAdapter(min_interval_s=0.0)
    monkeypatch.setattr(adapter, "_get", lambda url, params: _CSV)
    df = adapter.fetch("aapl.us", date(2024, 1, 1), date(2024, 1, 31))
    assert df.schema == OHLCV_SCHEMA
    assert df.height == 3
    assert df["ticker"].unique().to_list() == ["aapl.us"]
    assert df["date"].to_list()[0] == date(2024, 1, 2)


def test_stooq_date_filter(monkeypatch):
    adapter = StooqAdapter(min_interval_s=0.0)
    monkeypatch.setattr(adapter, "_get", lambda url, params: _CSV)
    df = adapter.fetch("aapl.us", date(2024, 1, 3), date(2024, 1, 3))
    assert df["date"].to_list() == [date(2024, 1, 3)]


def test_stooq_rejects_no_data(monkeypatch):
    adapter = StooqAdapter(min_interval_s=0.0)
    monkeypatch.setattr(adapter, "_get", lambda url, params: "No data")
    with pytest.raises(StooqError):
        adapter.fetch("bogus.xx", date(2024, 1, 1), date(2024, 1, 31))


def test_stooq_rejects_antibot_challenge(monkeypatch):
    """A 200 response carrying a JS proof-of-work page must raise, not parse."""

    challenge = (
        '<!DOCTYPE html><html><head></head><body><noscript>This site requires '
        "JavaScript to verify your browser.</noscript><script>/* PoW */</script></body></html>"
    )
    adapter = StooqAdapter(min_interval_s=0.0)
    monkeypatch.setattr(adapter, "_get", lambda url, params: challenge)
    with pytest.raises(StooqError, match="anti-bot"):
        adapter.fetch("aapl.us", date(2024, 1, 1), date(2024, 1, 31))


class _FakeAdapter(ProviderAdapter):
    """Returns a preset frame, so the ingestor can be tested without a vendor."""

    name = "fake"

    def __init__(self, frame: pl.DataFrame) -> None:
        self.frame = frame
        self.calls = 0

    def fetch(self, symbol, start, end):
        self.calls += 1
        return self.frame.filter((pl.col("date") >= start) & (pl.col("date") <= end))


def _frame(dates: list[date]) -> pl.DataFrame:
    n = len(dates)
    return pl.DataFrame(
        {
            "date": dates,
            "ticker": ["AAA"] * n,
            "open": [1.0] * n,
            "high": [1.0] * n,
            "low": [1.0] * n,
            "close": [float(i + 1) for i in range(n)],
            "volume": [100] * n,
        },
        schema=OHLCV_SCHEMA,
    )


def test_incremental_ingest_writes_then_appends_only_new(tmp_path):
    store = ParquetStore(tmp_path)
    full = _frame([date(2024, 1, d) for d in (2, 3, 4)])
    adapter = _FakeAdapter(full)
    ing = IncrementalIngestor(store, adapter)

    rec1 = ing.ingest("AAA", date(2024, 1, 1), date(2024, 1, 4))
    assert rec1 is not None and rec1.row_count == 3

    # Same data again: nothing new, no version written.
    rec2 = ing.ingest("AAA", date(2024, 1, 1), date(2024, 1, 4))
    assert rec2 is None

    # Extend the vendor history by two bars: only the new ones are appended.
    adapter.frame = _frame([date(2024, 1, d) for d in (2, 3, 4, 5, 8)])
    rec3 = ing.ingest("AAA", date(2024, 1, 1), date(2024, 1, 31))
    assert rec3 is not None and rec3.row_count == 2

    allrows = store.read(Layer.RAW, "AAA").sort("date")
    assert allrows.height == 5  # union, no duplicates
    assert allrows["date"].to_list()[-1] == date(2024, 1, 8)


class _Resp:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        return None


def test_retry_recovers_from_transient_error(monkeypatch):
    """The real retry decorator on _get retries a transient error then succeeds."""

    import requests

    adapter = StooqAdapter(min_interval_s=0.0)
    calls = {"n": 0}

    def flaky_get(url, params=None, timeout=None):
        calls["n"] += 1
        if calls["n"] < 2:
            raise requests.ConnectionError("transient")
        return _Resp(_CSV)

    monkeypatch.setattr(requests, "get", flaky_get)
    df = adapter.fetch("aapl.us", date(2024, 1, 1), date(2024, 1, 31))
    assert df.height == 3
    assert calls["n"] == 2  # one failure, one success
