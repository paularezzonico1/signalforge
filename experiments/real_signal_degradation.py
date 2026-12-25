"""Signal reliability vs data-corruption intensity, on REAL market data.

This is the real-data counterpart to experiments/signal_degradation.py. Where that
one plants a known signal in synthetic AR(1) returns, this one takes a panel of real
US large-cap daily bars from Yahoo (see signalforge.ingestion.YahooAdapter) and asks
the same question against genuine market structure:

  1. Is there a measurable cross-sectional signal in the clean real data? We report
     the information coefficient of short-horizon reversal and 20-day momentum.
  2. How much of that signal survives our controlled, ground-truth-known data
     defects (stale prints, missed splits) injected at rising intensity?

The honest distinction from the synthetic run: here there is NO ground-truth clean
signal handed to us by a generator. The clean IC is whatever the market actually
shows, noise and all. What we *do* control exactly is the corruption we add on top,
so the retained-IC curve still isolates the data-artifact component the project
exists to measure -- now layered on real returns rather than a planted process.

Real vendor data is not perfectly reproducible: Yahoo revises and re-adjusts its
history, so the printed numbers belong to the snapshot date recorded at the top of
the run. The fetched panel is cached under data/ (gitignored) so reruns are fast and
stable within a snapshot; delete the cache to refetch.

Run:
    python experiments/real_signal_degradation.py
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import polars as pl

from signalforge.corruption import MissedSplitInjector, StalePriceInjector
from signalforge.features import add_features
from signalforge.ingestion import YahooAdapter, YahooError
from signalforge.research import block_bootstrap_ci, information_coefficient

# A liquid, sector-diversified large-cap basket. Breadth matters more than the exact
# names: a cross-sectional IC needs enough names per day to rank.
TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM",
    "JNJ", "XOM", "PG", "KO", "PEP", "WMT", "HD", "CVX",
    "MRK", "ABBV", "BAC", "CSCO", "INTC", "VZ", "T", "DIS",
    "MCD", "NKE", "CAT", "BA", "GS", "IBM",
]
START, END = date(2016, 1, 1), date(2024, 12, 31)
INJECT_SEED = 7
SIGNAL_FEATURES = ["rev_1", "mom_20"]
CONTROL_FEATURES = ["rvol_20", "relvol_20"]
CACHE = Path(__file__).resolve().parent.parent / "data" / "real_panel.parquet"


def load_panel(*, refetch: bool = False) -> pl.DataFrame:
    """Fetch the real OHLCV panel from Yahoo, or load the cached snapshot."""

    if CACHE.exists() and not refetch:
        return pl.read_parquet(CACHE)

    adapter = YahooAdapter(min_interval_s=0.6)
    frames, failed = [], []
    for sym in TICKERS:
        try:
            frames.append(adapter.fetch(sym, START, END))
        except YahooError as exc:  # a delisted/renamed symbol must not abort the run
            failed.append((sym, str(exc)[:60]))
    if failed:
        print(f"WARNING: skipped {len(failed)} symbol(s): {[s for s, _ in failed]}")
    if not frames:
        raise SystemExit("No symbols fetched; Yahoo may be rate-limiting. Try again.")

    panel = pl.concat(frames).sort(["ticker", "date"])
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    panel.write_parquet(CACHE)
    return panel


def _ics(frame: pl.DataFrame) -> dict:
    feat = add_features(frame)
    return {f: information_coefficient(feat, f) for f in SIGNAL_FEATURES + CONTROL_FEATURES}


def _row(label: str, ics: dict, clean_ics: dict) -> None:
    cells = []
    for f in SIGNAL_FEATURES:
        ic = ics[f].mean_ic
        base = clean_ics[f].mean_ic
        retained = ic / base if base not in (0, None) and not np.isnan(base) else float("nan")
        cells.append(f"{ic:+.4f} ({retained:5.0%})")
    ctrl = " ".join(f"{ics[f].mean_ic:+.4f}" for f in CONTROL_FEATURES)
    print(f"{label:>22} | " + " | ".join(f"{c:>16}" for c in cells) + f" || {ctrl}")


def run() -> None:
    panel = load_panel()
    n_names = panel["ticker"].n_unique()
    d0, d1 = panel["date"].min(), panel["date"].max()
    print(f"REAL Yahoo data, snapshot {datetime.now(UTC):%Y-%m-%d}. "
          f"{n_names} tickers, {panel.height} bars, {d0}..{d1}.")
    print("Cells: corrupted IC (percent of clean IC retained). "
          "Clean IC is the market's, not planted; controls carry no thesis signal.\n")

    clean_ics = _ics(panel)
    header = f"{'corruption':>22} | " + " | ".join(f"{f:>16}" for f in SIGNAL_FEATURES)
    header += " || " + " ".join(CONTROL_FEATURES)
    print(header)
    print("-" * len(header))
    _row("clean (real)", clean_ics, clean_ics)

    print("\nStale prints (fraction of bars frozen):")
    for intensity in (0.02, 0.05, 0.10, 0.20, 0.40):
        corrupted = StalePriceInjector(intensity).inject(
            panel, np.random.default_rng(INJECT_SEED)
        ).corrupted
        _row(f"stale {intensity:.2f}", _ics(corrupted), clean_ics)

    print("\nMissed splits (unadjusted cliffs per ticker, each ~33%):")
    for k in (1, 2, 4, 8, 16):
        corrupted = MissedSplitInjector(log_ratio=-0.4, splits_per_ticker=k).inject(
            panel, np.random.default_rng(INJECT_SEED)
        ).corrupted
        _row(f"splits x{k}", _ics(corrupted), clean_ics)

    # Significance of the strongest signal's clean IC, via moving-block bootstrap.
    strongest = max(SIGNAL_FEATURES, key=lambda f: abs(clean_ics[f].mean_ic))
    res = clean_ics[strongest]
    lo, hi = block_bootstrap_ci(res.daily_ic, np.random.default_rng(0))
    print(
        f"\nClean {strongest} IC={res.mean_ic:+.4f} (t={res.ic_t_stat:+.1f}, "
        f"block-bootstrap 95% CI [{lo:+.4f}, {hi:+.4f}], {res.n_days} days)."
    )


if __name__ == "__main__":
    run()
