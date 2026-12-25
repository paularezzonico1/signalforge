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

Milestones 1 through 8 are complete and tested.

- `signalforge.storage.ParquetStore`: versioned Parquet lake with three layers
  (RAW append-only, VALIDATED full-snapshot, CORRUPTED experiment outputs), a
  DuckDB provenance catalog, Polars lazy scans, and point-in-time (`as_of`) reads.
- `signalforge.ingestion.SyntheticOHLCVGenerator`: the seeded, known-clean baseline
  for corruption experiments. Each day's randomness is a pure function of
  `(seed, ticker, calendar_day)` and the price path is anchored at a fixed date, so
  an incremental pull provably equals the matching slice of a full pull regardless
  of the query window. Uses a naive weekday calendar; real exchange holidays and
  corporate actions belong to normalization (not yet built). Synthetic results are
  always labeled synthetic and never mixed with real-vendor-data conclusions.
- `signalforge.corruption`: seeded defect injectors returning `(corrupted, ground_truth)`
  where ground truth marks exactly the defective bars (`StalePriceInjector`,
  `MissedSplitInjector`), plus `score_detections` (precision/recall/F1/FPR against
  that exact ground truth).
- `signalforge.validation`: anomaly detectors that carry severity, machine-readable
  evidence, and remediation. `StaleDetector` (deterministic) and
  `RollingMadReturnDetector` (per-asset robust z-score, strictly causal, warm-up
  gated). Every detector has a no-look-ahead prefix-invariance test.

- `signalforge.features`: causal feature library (momentum, reversal, realized
  volatility, relative volume). Every feature is shifted to use only `[.., t-1]`, so
  it never shares information with the contemporaneous return target it predicts.
- `signalforge.research`: signal evaluation. Cross-sectional Spearman information
  coefficient (with t-stat and the daily IC series), long/short quantile-spread
  Sharpe, and a moving-block bootstrap CI that respects the serial dependence of the
  daily IC series.
- `signalforge.ingestion` (adapters): `ProviderAdapter` interface with retry (only on
  transient errors) and rate limiting; the `StooqAdapter` and `YahooAdapter` (both
  payload-verified, not status-verified — Yahoo is the working real source after
  Stooq fell behind an anti-bot wall); and `IncrementalIngestor`, which appends only
  bars newer than what RAW already holds so ingestion never duplicates on-disk history.

The synthetic generator can plant a known momentum signal (`momentum_phi`), so the
clean information coefficient is real by construction and corruption experiments have
a true signal to degrade.

Findings (reproducible from `experiments/`):
- `reports/findings_missed_split.md` (synthetic) -- detector sensitivity vs defect magnitude.
- `reports/findings_signal_degradation.md` (synthetic) -- how much of a *planted* signal's
  IC survives rising corruption (stale prints erode it; sparse missed splits barely dent a
  rank-based IC).
- `reports/findings_real_signal_degradation.md` (**real Yahoo data**) -- the same
  experiment on a 30-name large-cap panel. Clean daily reversal has no edge
  distinguishable from zero; stale prints do not erode it but *manufacture* a large
  spurious reversal IC (~7x clean at 40% stale). Corruption creating signal, not just
  degrading it — the thesis in its sharpest form.
- `reports/findings_real_data_access.md` (real-world) -- why Stooq is unusable today.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests && pytest -q
```

Local-first: Python 3.11+, DuckDB + Parquet, CPU only. No cloud, no paid APIs.

### A note on real data

The corruption experiments are run two ways, always kept separate. The **synthetic**
runs plant a known signal so ground truth is exact. The **real** run
(`experiments/real_signal_degradation.py`) pulls a live large-cap panel from Yahoo
through `YahooAdapter` and injects the same controlled, ground-truth-known defects on
top of genuine market structure; detector precision/recall remains a synthetic-only
claim, since real data has no defect ground truth.

Yahoo is the working real source. Stooq, the original default, now sits behind a
JavaScript proof-of-work anti-bot wall that returns an HTTP 200 wrapping a non-data
HTML page; its adapter detects this and fails loudly rather than ingesting the
challenge page as prices (`reports/findings_real_data_access.md` — a live example of
the project's own thesis that a success status code is not valid data). The Yahoo
endpoint is unofficial and can rate-limit or change shape, so every response is
verified by payload (symbol match, OHLC arrays present) before a number is trusted.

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
  data (Stooq, Yahoo) the vendor supplies an already-adjusted series without a clean
  actions history, so the real-data reconstruction is necessarily incomplete. That
  limitation is itself a finding about what data integrity can be verified. The real
  panel in `findings_real_signal_degradation.md` is 30 currently-listed large caps and
  is therefore survivorship-biased by construction (see above); it demonstrates the
  instrument, and is not a cross-sectional claim about all equities.

## Reproducibility

Every stochastic function takes an explicit `numpy.random.Generator` or seed;
nothing touches global random state. Every write records provenance (provider,
version, row count, schema hash, ingestion timestamp, source versions, transform),
and reads can be pinned to a point in time.
