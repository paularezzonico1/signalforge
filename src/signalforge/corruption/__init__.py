"""Corruption laboratory: seeded defect injectors returning exact ground truth."""

from __future__ import annotations

from .base import GROUND_TRUTH_SCHEMA, CorruptionResult, Injector
from .evaluate import DetectionScore, score_detections
from .missed_split import MissedSplitInjector
from .stale import StalePriceInjector

__all__ = [
    "GROUND_TRUTH_SCHEMA",
    "CorruptionResult",
    "DetectionScore",
    "Injector",
    "MissedSplitInjector",
    "StalePriceInjector",
    "score_detections",
]
