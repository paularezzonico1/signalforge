"""Provenance primitives for the storage layer.

The whole project rests on being able to answer "what did I know, and when did I
know it." That requires recording, for every physical write, enough metadata to
reconstruct a past belief state. This module defines that record and the schema
fingerprint that lets us detect when a dataset's shape changed underneath us.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from enum import StrEnum

import polars as pl
from pydantic import BaseModel, ConfigDict, Field


class Layer(StrEnum):
    """The three storage layers.

    RAW is append-only (transaction time): each ingestion writes a new version
    holding only what is new, and raw history is their union. VALIDATED is a full
    snapshot recomputed on each normalization run, because a corporate action
    discovered today retroactively revises a bar from years ago, so it is a
    recomputation, not an append. CORRUPTED holds experiment outputs keyed to the
    seed and config that produced them.
    """

    RAW = "raw"
    VALIDATED = "validated"
    CORRUPTED = "corrupted"


def utc_now() -> datetime:
    """Timezone-aware current time in UTC.

    We centralize this so time is never read from an ambiguous local clock. Every
    ingestion timestamp is the transaction-time coordinate of the bitemporal
    model, so it must be unambiguous and comparable.
    """

    return datetime.now(tz=UTC)


def schema_hash(df: pl.DataFrame) -> str:
    """Order-sensitive fingerprint of a frame's schema (column names and dtypes).

    We hash the ordered (name, dtype) pairs rather than an unordered set because a
    column reordering is a genuine schema change a downstream join could silently
    depend on, so it should produce a different fingerprint and be flagged. We
    truncate to 16 hex chars: collision risk is negligible for the handful of
    schemas a dataset sees, and short hashes stay readable in the catalog.
    """

    items = [(name, str(dtype)) for name, dtype in zip(df.columns, df.dtypes, strict=True)]
    payload = json.dumps(items, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class ProvenanceRecord(BaseModel):
    """One physical write, with the lineage needed to reproduce and audit it.

    This is a Pydantic model rather than a bare dict so that malformed provenance
    (the thing that lets us trust everything else) fails loudly at the boundary
    instead of silently corrupting the catalog.
    """

    model_config = ConfigDict(frozen=True)

    version_id: str
    layer: Layer
    dataset: str
    provider: str
    # Path is stored relative to data_root so the lake is relocatable: moving the
    # directory must not break the catalog.
    path: str
    row_count: int = Field(ge=0)
    schema_hash: str
    # Transaction-time coordinate: when this version became known to the system.
    ingestion_ts: datetime
    # Lineage: the version_ids this write was derived from (empty for a raw pull).
    source_versions: tuple[str, ...] = ()
    # Why this write exists: a human-readable description of the transformation.
    transform: str = ""
    # Free-form, serialized to JSON in the catalog. Carries the seed and config for
    # CORRUPTED experiment outputs so they are reproducible from the record alone.
    extra: dict = Field(default_factory=dict)
