# SignalForge

A quantitative **data integrity and signal reliability** research instrument. The
research question: how much of an apparently profitable quantitative signal is
explained by subtle defects in the underlying data rather than by real structure
in the market?

This is not a price predictor or a trading dashboard. It is a controlled
experiment. We take a validated dataset, inject precisely characterized synthetic
defects at known locations and magnitudes, and measure what happens to information
coefficients, signal rankings, Sharpe ratios, turnover, and risk estimates as
corruption intensity rises. Because the defects are injected, ground truth is
known exactly, so detector precision and recall are measured, not asserted.

## Status

Milestone 1 (storage layer) is complete and tested. Nothing downstream exists yet.

- `signalforge.storage.ParquetStore`: versioned Parquet lake with three layers
  (RAW append-only, VALIDATED full-snapshot, CORRUPTED experiment outputs), a
  DuckDB provenance catalog, Polars lazy scans, and point-in-time (`as_of`) reads.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests && pytest -q
```

Local-first: Python 3.11+, DuckDB + Parquet, CPU only. No cloud, no paid APIs.

## Honesty caveats (read these)

These are load-bearing for interpreting any result this project produces.

- **Synthetic vs real data are never mixed.** A detector catching an *injected*
  defect says nothing about whether it catches a *real* vendor error. Results from
  the seeded synthetic fixture generator are always labeled synthetic and are
  never combined with real-vendor-data conclusions.
- **Survivorship bias is real and present.** Any universe built from
  currently-listed tickers excludes companies that delisted (bankruptcy, merger,
  acquisition) and therefore biases any backtest upward. We do not silently ignore
  this; backtests built on such a universe are upward-biased by construction.
- **Adjusted prices from free vendors are a point-in-time trap we can only
  partially escape.** A back-adjusted close is retroactively revised by every
  later corporate action, so a vendor's adjusted series today is not what a live
  backtest could have seen historically. We compute adjustments from an explicit
  timestamped actions table with an `as_of` cutoff. This is fully exercised on
  synthetic data, where we author the actions table as ground truth. On free real
  data (Stooq) the vendor supplies an already-adjusted series without a clean
  actions history, so the real-data reconstruction is necessarily incomplete. That
  limitation is itself a finding about what data integrity can be verified.

## Reproducibility

Every stochastic function takes an explicit `numpy.random.Generator` or seed;
nothing touches global random state. Every write records provenance (provider,
version, row count, schema hash, ingestion timestamp, source versions, transform),
and reads can be pinned to a point in time.
