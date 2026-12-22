"""ParquetStore: the versioned, point-in-time storage layer.

Every path is derived from instance state (self.data_root), never from a module
global, so two stores with different roots are fully isolated and tests cannot
leak into each other. Writes are serialized through a single reentrant lock that
spans both the Parquet write and the catalog insert, so the pair is atomic and a
reentrant call from write() into a locked helper cannot deadlock.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import polars as pl

from .catalog import ProvenanceCatalog
from .provenance import Layer, ProvenanceRecord, schema_hash, utc_now


class ParquetStore:
    """Versioned Parquet lake with a DuckDB provenance catalog and as_of reads."""

    def __init__(self, data_root: Path | str, *, catalog: ProvenanceCatalog | None = None) -> None:
        # All physical layout flows from this one instance attribute. Nothing in
        # this class consults a settings global for a path: that is the trap where
        # a store "accepts" data_root but silently reads elsewhere, breaking test
        # isolation. If it is not derived from self.data_root, it does not exist.
        self.data_root = Path(data_root)
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.catalog = catalog or ProvenanceCatalog(self.data_root / "catalog.duckdb")
        # Reentrant: write() holds the lock and then calls _register(), which takes
        # it again. A plain Lock would deadlock on that second acquire. See
        # test_write_is_reentrant for the guard that would hang on a non-reentrant
        # lock.
        self._lock = threading.RLock()

    def _new_version_id(self, ingestion_ts: datetime) -> str:
        """Time-prefixed unique id.

        The timestamp prefix makes ids sort chronologically (handy in listings and
        as a stable tie-break), while the uuid suffix guarantees uniqueness even
        for two writes sharing an injected timestamp in a test.
        """

        stamp = ingestion_ts.strftime("%Y%m%dT%H%M%S%fZ")
        return f"{stamp}_{uuid.uuid4().hex[:8]}"

    def _relpath(self, layer: Layer, dataset: str, version_id: str) -> str:
        return str(Path(layer.value) / dataset / f"{version_id}.parquet")

    def write(
        self,
        df: pl.DataFrame,
        *,
        layer: Layer,
        dataset: str,
        provider: str,
        transform: str = "",
        source_versions: Sequence[str] = (),
        ingestion_ts: datetime | None = None,
        extra: dict | None = None,
    ) -> ProvenanceRecord:
        """Write one version and register its provenance atomically.

        ingestion_ts is injectable (defaulting to now) for the same reason RNGs are
        injected elsewhere: point-in-time behavior must be testable by placing
        versions at controlled moments, and reproducibility forbids an implicit
        clock read buried in the write path.
        """

        ts = ingestion_ts or utc_now()
        with self._lock:
            version_id = self._new_version_id(ts)
            relpath = self._relpath(layer, dataset, version_id)
            abspath = self.data_root / relpath
            abspath.parent.mkdir(parents=True, exist_ok=True)
            df.write_parquet(abspath)
            record = ProvenanceRecord(
                version_id=version_id,
                layer=layer,
                dataset=dataset,
                provider=provider,
                path=relpath,
                row_count=df.height,
                schema_hash=schema_hash(df),
                ingestion_ts=ts,
                source_versions=tuple(source_versions),
                transform=transform,
                extra=extra or {},
            )
            self._register(record)
            return record

    def _register(self, record: ProvenanceRecord) -> None:
        # Re-takes the lock deliberately: write() already holds it. This models the
        # real trap (a public method and its helper both locking) and proves the
        # RLock choice with a path that a plain Lock could not survive.
        with self._lock:
            self.catalog.insert(record)

    def scan(
        self,
        layer: Layer,
        dataset: str,
        *,
        as_of: datetime | None = None,
    ) -> pl.LazyFrame:
        """Lazy point-in-time view of (layer, dataset) as known at as_of.

        RAW and CORRUPTED are append-only, so the view is the union of every
        version known by as_of. VALIDATED is a full snapshot recomputed each run,
        so the view is the single latest snapshot known by as_of, never a union
        (unioning snapshots would duplicate every row). We return a LazyFrame via
        scan_parquet so that datasets larger than RAM are never materialized just
        to be filtered or transformed downstream.
        """

        with self._lock:
            versions = self.catalog.versions(layer, dataset, as_of=as_of)
        if not versions:
            raise LookupError(
                f"no versions of {layer.value}/{dataset} known as of "
                f"{as_of if as_of is not None else 'now'}"
            )

        if layer is Layer.VALIDATED:
            # versions() is sorted oldest-first; the last one is the most recent
            # snapshot known by as_of.
            selected = [versions[-1]]
        else:
            selected = versions

        paths = [str(self.data_root / r.path) for r in selected]
        return pl.scan_parquet(paths)

    def read(
        self,
        layer: Layer,
        dataset: str,
        *,
        as_of: datetime | None = None,
    ) -> pl.DataFrame:
        """Eager convenience wrapper over scan(). Prefer scan() in pipelines."""

        return self.scan(layer, dataset, as_of=as_of).collect()

    def close(self) -> None:
        self.catalog.close()
