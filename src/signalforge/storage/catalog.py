"""DuckDB provenance catalog over the Parquet lake.

The data lives in Parquet; the catalog is the index that makes point-in-time
reads possible. We use DuckDB (not a second Parquet file) because the catalog is
mutable, append-heavy metadata that we query relationally by (layer, dataset,
ingestion_ts), which is exactly what an embedded SQL engine is for, and it keeps
us inside the "DuckDB + Parquet, no other database" constraint.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from .provenance import Layer, ProvenanceRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS provenance (
    version_id      VARCHAR PRIMARY KEY,
    layer           VARCHAR NOT NULL,
    dataset         VARCHAR NOT NULL,
    provider        VARCHAR NOT NULL,
    path            VARCHAR NOT NULL,
    row_count       BIGINT  NOT NULL,
    schema_hash     VARCHAR NOT NULL,
    -- Stored as naive UTC. DuckDB TIMESTAMP is timezone-naive; we normalize every
    -- value to UTC before insert and reattach UTC on read, so comparisons here are
    -- always in one clock and never depend on the machine's local zone.
    ingestion_ts    TIMESTAMP NOT NULL,
    source_versions VARCHAR NOT NULL,  -- JSON array of upstream version_ids
    transform       VARCHAR NOT NULL,
    extra           VARCHAR NOT NULL   -- JSON object
);
"""


def _to_naive_utc(ts: datetime) -> datetime:
    """Normalize any datetime to naive UTC for storage.

    A naive datetime is assumed to already be UTC (we only ever produce UTC via
    utc_now), which keeps us from silently shifting a value by the local offset.
    """

    if ts.tzinfo is None:
        return ts
    return ts.astimezone(UTC).replace(tzinfo=None)


def _from_naive_utc(ts: datetime) -> datetime:
    """Reattach UTC to a value read back from the catalog."""

    return ts.replace(tzinfo=UTC)


class ProvenanceCatalog:
    """Thin relational index recording every write and resolving versions by time.

    This class does no locking of its own: concurrency is owned by the store that
    holds it, so the store can take a single reentrant lock across the Parquet
    write and the catalog insert and keep them atomic together.
    """

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(str(self.db_path))
        self._conn.execute(_SCHEMA)

    def insert(self, record: ProvenanceRecord) -> None:
        self._conn.execute(
            """
            INSERT INTO provenance
                (version_id, layer, dataset, provider, path, row_count,
                 schema_hash, ingestion_ts, source_versions, transform, extra)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                record.version_id,
                record.layer.value,
                record.dataset,
                record.provider,
                record.path,
                record.row_count,
                record.schema_hash,
                _to_naive_utc(record.ingestion_ts),
                json.dumps(list(record.source_versions)),
                record.transform,
                json.dumps(record.extra),
            ],
        )

    def versions(
        self,
        layer: Layer,
        dataset: str,
        *,
        as_of: datetime | None = None,
    ) -> list[ProvenanceRecord]:
        """All versions of (layer, dataset) with ingestion_ts <= as_of, oldest first.

        Ordering by ingestion_ts (tie-broken by version_id, which is itself
        time-prefixed) gives a deterministic sequence. as_of is the heart of the
        point-in-time read: passing a past timestamp hides every version that was
        not yet known then, reconstructing the belief state of that moment.
        """

        sql = "SELECT * FROM provenance WHERE layer = ? AND dataset = ?"
        params: list = [layer.value, dataset]
        if as_of is not None:
            sql += " AND ingestion_ts <= ?"
            params.append(_to_naive_utc(as_of))
        sql += " ORDER BY ingestion_ts ASC, version_id ASC"
        rows = self._conn.execute(sql, params).fetchall()
        cols = [d[0] for d in self._conn.description]
        return [self._row_to_record(dict(zip(cols, row, strict=True))) for row in rows]

    @staticmethod
    def _row_to_record(row: dict) -> ProvenanceRecord:
        return ProvenanceRecord(
            version_id=row["version_id"],
            layer=Layer(row["layer"]),
            dataset=row["dataset"],
            provider=row["provider"],
            path=row["path"],
            row_count=row["row_count"],
            schema_hash=row["schema_hash"],
            ingestion_ts=_from_naive_utc(row["ingestion_ts"]),
            source_versions=tuple(json.loads(row["source_versions"])),
            transform=row["transform"],
            extra=json.loads(row["extra"]),
        )

    def close(self) -> None:
        self._conn.close()
