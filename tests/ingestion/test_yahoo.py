"""Offline tests for the Yahoo adapter.

No network: the adapter's JSON fetch is monkeypatched to return a canned chart
payload shaped exactly like Yahoo's `v8/finance/chart` response. This keeps the
suite deterministic and runnable on a CI box with no internet.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

import pytest

from signalforge.ingestion import YahooAdapter, YahooError
from signalforge.ingestion.providers import OHLCV_SCHEMA

_GMT_OFFSET = -18000  # US/Eastern standard time, as Yahoo reports for NYSE/Nasdaq.


def _ts(d: date) -> int:
    """Epoch seconds for the 09:30 local session open of a date (US/Eastern)."""

    # 14:30 UTC minus the -5h offset Yahoo applies back = 09:30 local.
    return int(datetime(d.year, d.month, d.day, 14, 30, tzinfo=UTC).timestamp())


def _payload(symbol: str, rows: list[tuple[date, float, float, float, float, int | None]]) -> str:
    """Build a Yahoo chart JSON body; a None close/volume models a vendor gap."""

    return json.dumps(
        {
            "chart": {
                "error": None,
                "result": [
                    {
                        "meta": {"symbol": symbol, "gmtoffset": _GMT_OFFSET},
                        "timestamp": [_ts(r[0]) for r in rows],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [r[1] for r in rows],
                                    "high": [r[2] for r in rows],
                                    "low": [r[3] for r in rows],
                                    "close": [r[4] for r in rows],
                                    "volume": [r[5] for r in rows],
                                }
                            ]
                        },
                    }
                ],
            }
        }
    )


_ROWS = [
    (date(2024, 1, 2), 100.0, 101.0, 99.0, 100.5, 1000),
    (date(2024, 1, 3), 100.5, 102.0, 100.0, 101.5, 1200),
    (date(2024, 1, 4), 101.5, 103.0, 101.0, 102.5, 900),
]


def _adapter(body: str) -> YahooAdapter:
    adapter = YahooAdapter(min_interval_s=0.0)
    adapter._get = lambda symbol, params: body  # type: ignore[method-assign]
    return adapter


def test_yahoo_parse_normalizes_schema():
    adapter = _adapter(_payload("AAPL", _ROWS))
    df = adapter.fetch("AAPL", date(2024, 1, 1), date(2024, 1, 31))
    assert df.schema == OHLCV_SCHEMA
    assert df.height == 3
    assert df["ticker"].unique().to_list() == ["AAPL"]
    assert df["date"].to_list() == [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
    assert df["close"].to_list() == [100.5, 101.5, 102.5]


def test_yahoo_date_filter():
    adapter = _adapter(_payload("AAPL", _ROWS))
    df = adapter.fetch("AAPL", date(2024, 1, 3), date(2024, 1, 3))
    assert df["date"].to_list() == [date(2024, 1, 3)]


def test_yahoo_drops_rows_with_null_fields():
    """A holiday/halt bar comes back as nulls; it must be dropped, not coerced."""

    rows = _ROWS + [(date(2024, 1, 5), None, None, None, None, None)]  # type: ignore[list-item]
    adapter = _adapter(_payload("AAPL", rows))
    df = adapter.fetch("AAPL", date(2024, 1, 1), date(2024, 1, 31))
    assert df.height == 3
    assert date(2024, 1, 5) not in df["date"].to_list()


def test_yahoo_rejects_symbol_mismatch():
    """A body answering for a different symbol must raise, not be ingested."""

    adapter = _adapter(_payload("MSFT", _ROWS))
    with pytest.raises(YahooError, match="asked for"):
        adapter.fetch("AAPL", date(2024, 1, 1), date(2024, 1, 31))


def test_yahoo_rejects_non_json_body():
    """A 200 carrying an HTML block page must raise, not parse as data."""

    adapter = _adapter("<!DOCTYPE html><html><body>Too Many Requests</body></html>")
    with pytest.raises(YahooError, match="non-JSON"):
        adapter.fetch("AAPL", date(2024, 1, 1), date(2024, 1, 31))


def test_yahoo_rejects_error_block():
    body = json.dumps({"chart": {"error": {"code": "Not Found"}, "result": None}})
    adapter = _adapter(body)
    with pytest.raises(YahooError, match="error"):
        adapter.fetch("AAPL", date(2024, 1, 1), date(2024, 1, 31))


def test_yahoo_rejects_empty_result():
    body = json.dumps({"chart": {"error": None, "result": [{"meta": {"symbol": "AAPL"}}]}})
    adapter = _adapter(body)
    with pytest.raises(YahooError, match="no usable data"):
        adapter.fetch("AAPL", date(2024, 1, 1), date(2024, 1, 31))


def test_yahoo_http_404_becomes_yahoo_error(monkeypatch):
    """An unknown symbol is a 404 at Yahoo; it surfaces as one error type."""

    import requests

    adapter = YahooAdapter(min_interval_s=0.0)

    def boom(url, params=None, headers=None, timeout=None):
        resp = requests.Response()
        resp.status_code = 404
        return resp

    monkeypatch.setattr(requests, "get", boom)
    with pytest.raises(YahooError, match="HTTP error"):
        adapter.fetch("ZZZZ", date(2024, 1, 1), date(2024, 1, 31))


class _Resp:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        return None


def test_yahoo_retry_recovers_from_transient_error(monkeypatch):
    """The real retry decorator on _get retries a transient error then succeeds."""

    import requests

    adapter = YahooAdapter(min_interval_s=0.0)
    calls = {"n": 0}
    body = _payload("AAPL", _ROWS)

    def flaky_get(url, params=None, headers=None, timeout=None):
        calls["n"] += 1
        if calls["n"] < 2:
            raise requests.ConnectionError("transient")
        return _Resp(body)

    monkeypatch.setattr(requests, "get", flaky_get)
    df = adapter.fetch("AAPL", date(2024, 1, 1), date(2024, 1, 31))
    assert df.height == 3
    assert calls["n"] == 2  # one failure, one success
