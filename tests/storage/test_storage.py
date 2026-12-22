"""Tests for the storage layer.

These are not smoke tests. Each one pins a guarantee the rest of the project
assumes: append-only history, point-in-time correctness, schema-change detection,
deadlock-free writes, and data_root isolation.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from signalforge.storage import Layer, ParquetStore, schema_hash


def _bars(close: list[float]) -> pl.DataFrame:
    return pl.DataFrame({"ticker": ["AAA"] * len(close), "close": close})


def test_write_read_roundtrip(tmp_path):
    store = ParquetStore(tmp_path)
    df = _bars([1.0, 2.0, 3.0])
    rec = store.write(df, layer=Layer.RAW, dataset="prices", provider="synthetic")
    out = store.read(Layer.RAW, dataset="prices")
    assert out.sort("close").to_dict(as_series=False) == df.to_dict(as_series=False)
    assert rec.row_count == 3
    assert rec.schema_hash == schema_hash(df)


def test_raw_is_append_only_union(tmp_path):
    store = ParquetStore(tmp_path)
    store.write(_bars([1.0]), layer=Layer.RAW, dataset="prices", provider="synthetic")
    store.write(_bars([2.0, 3.0]), layer=Layer.RAW, dataset="prices", provider="synthetic")
    # Two incremental pulls; raw history is their union, nothing overwritten.
    out = store.read(Layer.RAW, dataset="prices")
    assert sorted(out["close"].to_list()) == [1.0, 2.0, 3.0]


def test_point_in_time_hides_future_versions(tmp_path):
    store = ParquetStore(tmp_path)
    t0 = datetime(2020, 1, 1, tzinfo=UTC)
    t1 = t0 + timedelta(days=1)
    store.write(_bars([1.0]), layer=Layer.RAW, dataset="prices",
                provider="synthetic", ingestion_ts=t0)
    store.write(_bars([2.0]), layer=Layer.RAW, dataset="prices",
                provider="synthetic", ingestion_ts=t1)

    # As of t0 we could only know the first pull.
    as_of_t0 = store.read(Layer.RAW, dataset="prices", as_of=t0)
    assert as_of_t0["close"].to_list() == [1.0]

    # Reading between the two writes still sees only the first.
    mid = t0 + timedelta(hours=12)
    assert store.read(Layer.RAW, dataset="prices", as_of=mid)["close"].to_list() == [1.0]

    # Now (no as_of) sees both.
    assert sorted(store.read(Layer.RAW, dataset="prices")["close"].to_list()) == [1.0, 2.0]


def test_validated_returns_latest_snapshot_not_union(tmp_path):
    store = ParquetStore(tmp_path)
    t0 = datetime(2020, 1, 1, tzinfo=UTC)
    t1 = t0 + timedelta(days=30)
    # VALIDATED is recomputed in full each run. A later recompute revised the close.
    store.write(_bars([10.0, 11.0]), layer=Layer.VALIDATED, dataset="prices",
                provider="normalizer", ingestion_ts=t0)
    store.write(_bars([20.0, 21.0]), layer=Layer.VALIDATED, dataset="prices",
                provider="normalizer", ingestion_ts=t1)

    # Latest snapshot only: 2 rows, the revised values. A union would give 4 rows.
    latest = store.read(Layer.VALIDATED, dataset="prices")
    assert latest.height == 2
    assert sorted(latest["close"].to_list()) == [20.0, 21.0]

    # As of t0, the old snapshot is the belief state: the pre-revision values.
    old = store.read(Layer.VALIDATED, dataset="prices", as_of=t0)
    assert sorted(old["close"].to_list()) == [10.0, 11.0]


def test_schema_hash_detects_reorder_and_dtype(tmp_path):
    a = pl.DataFrame({"x": [1], "y": [2.0]})
    b = pl.DataFrame({"y": [2.0], "x": [1]})  # reordered columns
    c = pl.DataFrame({"x": [1.0], "y": [2.0]})  # x is now float
    assert schema_hash(a) != schema_hash(b)
    assert schema_hash(a) != schema_hash(c)
    assert schema_hash(a) == schema_hash(pl.DataFrame({"x": [9], "y": [8.0]}))


def test_missing_dataset_raises(tmp_path):
    store = ParquetStore(tmp_path)
    with pytest.raises(LookupError):
        store.read(Layer.RAW, dataset="does_not_exist")


def test_write_is_reentrant(tmp_path):
    """write() holds the lock and calls a locked helper; a plain Lock would hang.

    We run the write in a watchdog thread and fail if it does not finish promptly.
    On a non-reentrant lock the second acquire blocks forever and the thread never
    joins.
    """

    store = ParquetStore(tmp_path)
    done = threading.Event()

    def _do() -> None:
        store.write(_bars([1.0]), layer=Layer.RAW, dataset="prices", provider="synthetic")
        done.set()

    t = threading.Thread(target=_do, daemon=True)
    t.start()
    t.join(timeout=5.0)
    assert done.is_set(), "write() deadlocked: reentrant lock acquire blocked"


def test_data_root_isolation(tmp_path):
    """Two stores with different roots must not see each other's data."""

    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    store_a = ParquetStore(root_a)
    store_b = ParquetStore(root_b)
    store_a.write(_bars([1.0]), layer=Layer.RAW, dataset="prices", provider="synthetic")

    # B has no such dataset: isolation holds, no bleed through a shared global.
    with pytest.raises(LookupError):
        store_b.read(Layer.RAW, dataset="prices")
    assert (root_a / "catalog.duckdb").exists()
    assert (root_b / "catalog.duckdb").exists()


def test_provenance_record_is_persisted(tmp_path):
    store = ParquetStore(tmp_path)
    rec = store.write(
        _bars([1.0, 2.0]),
        layer=Layer.CORRUPTED,
        dataset="exp1",
        provider="corruptor",
        transform="stale_price injection",
        source_versions=("v_upstream",),
        extra={"seed": 42, "intensity": 0.1},
    )
    got = store.catalog.versions(Layer.CORRUPTED, "exp1")
    assert len(got) == 1
    assert got[0].version_id == rec.version_id
    assert got[0].source_versions == ("v_upstream",)
    assert got[0].extra == {"seed": 42, "intensity": 0.1}
    assert got[0].transform == "stale_price injection"
