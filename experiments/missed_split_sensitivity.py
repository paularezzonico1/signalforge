"""Detection sensitivity of the rolling robust-MAD detector vs missed-split magnitude.

SYNTHETIC EXPERIMENT. Every number this produces is from seeded synthetic data and
says nothing about catching real vendor errors. It is a controlled measurement of
how detector recall and precision respond to the size of an injected defect.

Run:
    python experiments/missed_split_sensitivity.py

The curve is the point: recall is a smooth function of defect magnitude relative to
each asset's own volatility, precision is bounded from above by the clean-data
false-positive floor (genuine extreme moves the detector cannot distinguish from
injected ones), and recall plateaus below 1.0 because some splits land in the
detector's warm-up window and are unflaggable without look-ahead.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from datetime import date

import numpy as np
import polars as pl

from signalforge.corruption import MissedSplitInjector, score_detections
from signalforge.ingestion import SyntheticConfig, SyntheticOHLCVGenerator
from signalforge.validation import RollingMadReturnDetector

# Fixed so the committed findings are reproducible to the digit.
GEN_SEED = 2024
INJECT_SEED = 1
N_TICKERS = 60
START, END = date(2014, 1, 1), date(2023, 12, 31)
WINDOW, THRESHOLD = 60, 5.0
LOG_RATIOS = [0.02, 0.03, 0.05, 0.08, 0.12, 0.20, 0.35, 0.69]


def run() -> pl.DataFrame:
    gen = SyntheticOHLCVGenerator(SyntheticConfig(seed=GEN_SEED))
    tickers = [f"T{i:02d}" for i in range(N_TICKERS)]
    clean = gen.generate_many(tickers, START, END)
    det = RollingMadReturnDetector(window=WINDOW, threshold=THRESHOLD)

    clean_hits = det.detect(clean)
    print(
        f"Universe: {clean.height} bars, {N_TICKERS} tickers, {START}..{END}. "
        f"Clean-data flags: {clean_hits.height} (FPR={clean_hits.height / clean.height:.5f})\n"
    )

    header = (
        f"{'|log_ratio|':>11} {'approx move':>11} | {'defects':>7} {'TP':>4} {'FP':>4} "
        f"{'FN':>4} | {'precision':>9} {'recall':>7} {'F1':>5} | {'FPR':>7}"
    )
    print(header)
    print("-" * len(header))

    records = []
    for lr in LOG_RATIOS:
        res = MissedSplitInjector(log_ratio=-lr).inject(clean, np.random.default_rng(INJECT_SEED))
        hits = det.detect(res.corrupted)
        s = score_detections(
            res.ground_truth, hits, res.corrupted, defect_type="missed_split", intensity=lr
        )
        pr = f"{s.precision:.4f}" if not math.isnan(s.precision) else "  n/a"
        f1 = f"{s.f1:.3f}" if not math.isnan(s.f1) else "  nan"
        print(
            f"{lr:>11.2f} {1 - math.exp(-lr):>10.1%} | {s.n_defects:>7} {s.tp:>4} {s.fp:>4} "
            f"{s.fn:>4} | {pr:>9} {s.recall:>7.4f} {f1:>5} | {s.false_positive_rate:>7.5f}"
        )
        records.append(asdict(s))

    return pl.DataFrame(records)


if __name__ == "__main__":
    run()
