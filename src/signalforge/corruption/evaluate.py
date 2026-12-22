"""Evaluation harness: score detections against exact corruption ground truth.

Because defects are injected, the defective set is known exactly, so these are
measured quantities, not estimates. We score at the bar level, keyed by
(ticker, date). Precision and recall are left undefined (NaN) rather than forced
to a number when their denominator is zero, because reporting a confident 1.0 for
"flagged nothing, and there was nothing to flag" would misrepresent a vacuous
case as a result. Detection latency is intentionally not reported here: this first
detector flags on the same bar, so latency is trivially zero, and a latency metric
is only meaningful for lagging detectors (change-point), which do not exist yet.
Reporting a hardcoded zero as a finding would violate the project's honesty rule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class DetectionScore:
    defect_type: str
    intensity: float | None
    n_bars: int
    n_defects: int
    n_detections: int
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    false_positive_rate: float


def _keys(df: pl.DataFrame) -> set[tuple]:
    if df.height == 0:
        return set()
    return set(zip(df["ticker"].to_list(), df["date"].to_list(), strict=True))


def score_detections(
    ground_truth: pl.DataFrame,
    detections: pl.DataFrame,
    universe: pl.DataFrame,
    *,
    defect_type: str,
    intensity: float | None = None,
) -> DetectionScore:
    """Confusion-matrix scoring of detected bars against defective bars.

    universe is every bar that was evaluated (the corrupted frame), so its row
    count is the denominator for true negatives and the false-positive rate.
    """

    defective = _keys(ground_truth)
    detected = _keys(detections.select(["ticker", "date"]).unique())
    total = universe.select(["ticker", "date"]).unique().height

    tp = len(defective & detected)
    fp = len(detected - defective)
    fn = len(defective - detected)
    tn = total - tp - fp - fn

    precision = tp / (tp + fp) if (tp + fp) > 0 else math.nan
    recall = tp / (tp + fn) if (tp + fn) > 0 else math.nan
    if math.isnan(precision) or math.isnan(recall) or (precision + recall) == 0:
        f1 = math.nan
    else:
        f1 = 2 * precision * recall / (precision + recall)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else math.nan

    return DetectionScore(
        defect_type=defect_type,
        intensity=intensity,
        n_bars=total,
        n_defects=len(defective),
        n_detections=len(detected),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=precision,
        recall=recall,
        f1=f1,
        false_positive_rate=fpr,
    )
