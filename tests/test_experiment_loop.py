"""End-to-end walking skeleton: clean -> inject -> detect -> score.

This is the smallest complete instance of the project's central loop. It proves
the pieces compose and the harness is correct. The deterministic detector against
an exact-repeat defect is the easy case, so near-perfect scores here establish
harness correctness, not detector prowess. The hard, imperfect cases (statistical
detectors, subtle defects) come in later milestones.
"""

from __future__ import annotations

from datetime import date

import numpy as np

from signalforge.corruption import StalePriceInjector, score_detections
from signalforge.ingestion import SyntheticConfig, SyntheticOHLCVGenerator
from signalforge.validation import StaleDetector


def test_stale_loop_recovers_ground_truth():
    clean = SyntheticOHLCVGenerator(SyntheticConfig(seed=11)).generate_many(
        ["AAA", "BBB", "CCC"], date(2019, 1, 1), date(2021, 12, 31)
    )
    res = StalePriceInjector(intensity=0.08).inject(clean, np.random.default_rng(123))
    detections = StaleDetector().detect(res.corrupted)
    score = score_detections(
        res.ground_truth, detections, res.corrupted,
        defect_type="stale_price", intensity=0.08,
    )
    assert score.n_defects > 0
    # Exact-repeat defect, structural detector: the loop recovers ground truth.
    assert score.recall == 1.0
    assert score.precision == 1.0
    assert score.false_positive_rate == 0.0
