"""Detector interface.

A detector consumes a frame of bars and returns anomalies. Every anomaly carries
a severity, machine-readable evidence, and a recommended remediation, so a finding
is actionable and auditable rather than a bare boolean. Detectors must obey the
no-look-ahead rule: the judgement for row t may use only rows up to t, never the
future. We enforce that with an explicit test (detection on a prefix must equal
detection on the full series restricted to that prefix), and we write detectors
with Polars shift (which reaches backward) rather than any forward-looking window.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import ClassVar

import polars as pl


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# Anomalies are returned as a frame (not objects) so set operations against ground
# truth and aggregation across detectors stay cheap. evidence is a JSON string so
# the schema is fixed while the payload can vary per detector.
ANOMALY_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.String(),
    "date": pl.Date(),
    "detector": pl.String(),
    "severity": pl.String(),
    "evidence": pl.String(),
    "remediation": pl.String(),
}


class Detector(ABC):
    """Base class for anomaly detectors."""

    name: ClassVar[str]

    @abstractmethod
    def detect(self, df: pl.DataFrame) -> pl.DataFrame:
        """Return anomalies in ANOMALY_SCHEMA, one row per flagged bar."""

    @staticmethod
    def _require_ohlc(df: pl.DataFrame) -> None:
        required = {"ticker", "date", "open", "high", "low", "close"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"frame is missing required columns: {sorted(missing)}")

    @staticmethod
    def _empty() -> pl.DataFrame:
        return pl.DataFrame(schema=ANOMALY_SCHEMA)
