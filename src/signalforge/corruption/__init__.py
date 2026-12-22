"""Corruption laboratory: seeded defect injectors returning exact ground truth."""

from __future__ import annotations

from .base import GROUND_TRUTH_SCHEMA, CorruptionResult, Injector
from .evaluate import DetectionScore, score_detections
from .stale import StalePriceInjector

__all__ = [
    "GROUND_TRUTH_SCHEMA",
    "CorruptionResult",
    "DetectionScore",
    "Injector",
    "StalePriceInjector",
    "score_detections",
]
