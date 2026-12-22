"""Data integrity engine: deterministic rules and statistical anomaly detectors."""

from __future__ import annotations

from .base import ANOMALY_SCHEMA, Detector, Severity
from .stale import StaleDetector

__all__ = ["ANOMALY_SCHEMA", "Detector", "Severity", "StaleDetector"]
