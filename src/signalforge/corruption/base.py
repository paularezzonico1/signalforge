"""Corruption injector interface.

The experiment is only controlled if ground truth is exact. Every injector returns
the corrupted frame together with a ground-truth table that marks precisely the
rows it changed, no more and no less. That exactness is what lets detector
precision and recall be measured rather than asserted, so it is tested directly
(the set of rows that actually changed must equal the ground-truth set).

Injectors are pure functions of (frame, Generator). They never read or advance
global random state, and the same Generator state always yields the same result,
so an experiment is reproducible from its seed alone.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import polars as pl

# One row per defective bar. We key on (ticker, date) because that is the natural
# key of a daily OHLCV panel, and record the original and resulting close so a
# defect is auditable from the ground truth alone. Evaluation matches detector
# hits to these rows by (ticker, date).
GROUND_TRUTH_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.String(),
    "date": pl.Date(),
    "defect_type": pl.String(),
    "orig_close": pl.Float64(),
    "new_close": pl.Float64(),
}


@dataclass(frozen=True)
class CorruptionResult:
    """A corrupted frame and the exact ground truth of what was changed."""

    corrupted: pl.DataFrame
    ground_truth: pl.DataFrame
    defect_type: str
    params: dict = field(default_factory=dict)


class Injector(ABC):
    """Base class for defect injectors.

    Subclasses declare a defect_type and implement inject(). Keeping inject() a
    function of an explicit Generator (not a seed) lets a single experiment run
    several injectors off one seeded stream without any of them reaching for a
    global RNG.
    """

    defect_type: ClassVar[str]

    @abstractmethod
    def inject(self, df: pl.DataFrame, rng: np.random.Generator) -> CorruptionResult:
        """Return a corrupted copy of df plus the ground truth of the changes."""

    @staticmethod
    def _require_ohlc(df: pl.DataFrame) -> None:
        required = {"ticker", "date", "open", "high", "low", "close"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"frame is missing required columns: {sorted(missing)}")

    @staticmethod
    def _empty_ground_truth() -> pl.DataFrame:
        return pl.DataFrame(schema=GROUND_TRUTH_SCHEMA)
