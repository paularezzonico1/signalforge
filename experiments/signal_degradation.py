"""Signal reliability vs data-corruption intensity (the primary experiment).

SYNTHETIC DATA ONLY. A known momentum signal is planted in the generator (AR(1)
returns), so the clean information coefficient is real and positive by construction.
We then corrupt the same data with each defect class at rising intensity, recompute
the IC exactly as a researcher unaware of the defects would, and measure how much of
the true signal survives. The gap between the clean IC and the corrupted IC is the
quantity the whole project is about: the part of a measured signal that is an
artifact of the data rather than of the market.

Run:
    python experiments/signal_degradation.py
"""

from __future__ import annotations

from datetime import date

import numpy as np

from signalforge.corruption import MissedSplitInjector, StalePriceInjector
from signalforge.features import add_features
from signalforge.ingestion import SyntheticConfig, SyntheticOHLCVGenerator
from signalforge.research import block_bootstrap_ci, information_coefficient

PHI = 0.15
GEN_SEED = 2024
INJECT_SEED = 7
N_TICKERS = 40
START, END = date(2015, 1, 2), date(2023, 12, 31)
SIGNAL_FEATURES = ["rev_1", "mom_20"]
CONTROL_FEATURES = ["rvol_20", "relvol_20"]


def _ics(frame):
    feat = add_features(frame)
    return {f: information_coefficient(feat, f) for f in SIGNAL_FEATURES + CONTROL_FEATURES}


def _row(label, ics, clean_ics):
    cells = []
    for f in SIGNAL_FEATURES:
        ic = ics[f].mean_ic
        retained = ic / clean_ics[f].mean_ic if clean_ics[f].mean_ic != 0 else float("nan")
        cells.append(f"{ic:+.4f} ({retained:5.0%})")
    ctrl = " ".join(f"{ics[f].mean_ic:+.4f}" for f in CONTROL_FEATURES)
    print(f"{label:>22} | " + " | ".join(f"{c:>16}" for c in cells) + f" || {ctrl}")


def run() -> None:
    gen = SyntheticOHLCVGenerator(SyntheticConfig(seed=GEN_SEED, momentum_phi=PHI))
    tickers = [f"T{i:02d}" for i in range(N_TICKERS)]
    clean = gen.generate_many(tickers, START, END)
    clean_ics = _ics(clean)

    header = f"{'corruption':>22} | " + " | ".join(f"{f:>16}" for f in SIGNAL_FEATURES)
    header += " || " + " ".join(f"{f}" for f in CONTROL_FEATURES)
    print(f"Planted momentum phi={PHI}, {N_TICKERS} tickers, {START}..{END}.")
    print("Cells: corrupted IC (percent of clean IC retained). Controls carry no planted signal.\n")
    print(header)
    print("-" * len(header))
    _row("clean", clean_ics, clean_ics)

    print("\nStale prints (fraction of bars frozen):")
    for intensity in (0.02, 0.05, 0.10, 0.20, 0.40):
        corrupted = StalePriceInjector(intensity).inject(
            clean, np.random.default_rng(INJECT_SEED)
        ).corrupted
        _row(f"stale {intensity:.2f}", _ics(corrupted), clean_ics)

    print("\nMissed splits (unadjusted cliffs per ticker, each ~33%):")
    for k in (1, 2, 4, 8, 16):
        corrupted = MissedSplitInjector(log_ratio=-0.4, splits_per_ticker=k).inject(
            clean, np.random.default_rng(INJECT_SEED)
        ).corrupted
        _row(f"splits x{k}", _ics(corrupted), clean_ics)

    # Significance of the strongest signal's clean IC, via block bootstrap.
    rev = clean_ics["rev_1"]
    lo, hi = block_bootstrap_ci(rev.daily_ic, np.random.default_rng(0))
    print(
        f"\nClean rev_1 IC={rev.mean_ic:+.4f} (t={rev.ic_t_stat:+.1f}, "
        f"block-bootstrap 95% CI [{lo:+.4f}, {hi:+.4f}], {rev.n_days} days)."
    )


if __name__ == "__main__":
    run()
