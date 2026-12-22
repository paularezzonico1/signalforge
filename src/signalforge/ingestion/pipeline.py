"""Incremental ingestion into the RAW layer.

Enforces the "never re-ingest what is already on disk" rule at the storage
boundary: it reads the latest date already held for a symbol and writes only bars
strictly newer than that. If a vendor (like Stooq) can only return full history,
the extra rows are fetched but never rewritten, so RAW stays append-only and free of
duplicates, and a no-op pull writes nothing at all.
"""

from __future__ import annotations

from datetime import date, datetime

import polars as pl

from ..storage import Layer, ParquetStore, ProvenanceRecord
from .providers import ProviderAdapter


class IncrementalIngestor:
    """Fetch a symbol and append only its new bars to RAW."""

    def __init__(self, store: ParquetStore, adapter: ProviderAdapter) -> None:
        self.store = store
        self.adapter = adapter

    def _latest_known(self, dataset: str) -> date | None:
        try:
            got = self.store.scan(Layer.RAW, dataset).select(pl.col("date").max()).collect()
        except LookupError:
            return None
        return got.item()

    def ingest(
        self,
        symbol: str,
        start: date,
        end: date,
        *,
        ingestion_ts: datetime | None = None,
    ) -> ProvenanceRecord | None:
        """Ingest new bars for symbol. Returns the new version, or None if nothing new.

        The dataset name is the symbol, so each symbol's RAW history is the union of
        its incremental versions.
        """

        dataset = symbol
        latest = self._latest_known(dataset)
        fetched = self.adapter.fetch(symbol, start, end)
        new = fetched.filter(pl.col("date") > latest) if latest is not None else fetched
        if new.height == 0:
            return None  # fully caught up: do not write an empty version
        return self.store.write(
            new,
            layer=Layer.RAW,
            dataset=dataset,
            provider=self.adapter.name,
            transform=f"incremental fetch [{start}..{end}]",
            ingestion_ts=ingestion_ts,
            extra={"symbol": symbol, "new_rows": new.height},
        )
