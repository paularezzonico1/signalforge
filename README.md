# SignalForge

**How much of a "profitable" trading signal is real — and how much is just your data lying to you?**

SignalForge is a Python research tool that answers that question. It takes clean
price data, injects *known* data defects (stale prices, missed stock splits) at
precise locations, and measures how a signal's apparent profitability changes. Because
every defect is planted, the ground truth is known exactly — so nothing has to be
guessed.

It is **not** a price predictor or a trading bot. It is a measuring instrument for
data integrity.

## The headline result

Running the experiment on 10 years of real large-cap stock data (2016–2024):

- A simple daily **reversal signal shows no real edge** — its predictive power is
  statistically indistinguishable from zero.
- But feeding it **stale prices doesn't weaken the signal — it invents one.** With 40%
  of prices stale, the signal's *measured* skill jumps to about **7× its clean value**
  and looks strongly profitable.

![Reversal skill (rank IC) rising far above its clean, near-zero value as the share of stale prices increases](reports/assets/real_stale_degradation.svg)

In other words: a researcher using a glitchy data feed would "discover" a winning
strategy that is almost entirely a **data artifact**. (This reproduces a known
result in finance — the Lo–MacKinlay non-synchronous-trading effect — from scratch.)

The chart above is regenerated from the cached panel by
`python experiments/plot_real_degradation.py`. See [`reports/`](reports/) for the
full write-ups and numbers.

## How it works

```
clean data  ──►  inject known defect  ──►  recompute the signal  ──►  measure the damage
                 (ground truth saved)
```

Two ways to run it, always kept separate:
- **Synthetic** — a signal is planted in generated data, so we know the "true" answer and
  can score a defect detector's precision and recall exactly.
- **Real** — a live panel of stocks is pulled from Yahoo Finance, and the same controlled
  defects are injected on top of genuine market behavior.

## What's inside

- **Storage** — a versioned Parquet data lake with point-in-time reads, so a backtest
  can only ever see data that existed *at that date* (no accidental peeking at the future).
- **Features** — momentum, reversal, volatility and volume signals, each built to use only
  past data, with automated tests that catch look-ahead bias.
- **Detectors** — statistical anomaly detectors that flag suspicious prices, scored against
  the known ground truth (precision / recall / F1).
- **Evaluation** — rank-based signal skill (information coefficient) with honest
  significance testing (bootstrap confidence intervals).
- **Data adapters** — fetchers for Yahoo Finance and Stooq that verify the *content* of a
  response, not just its HTTP status (see the caveats — this caught a real bug).

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                                     # run the 72 tests
python experiments/signal_degradation.py      # synthetic experiment
python experiments/real_signal_degradation.py # real data (fetches from Yahoo)
```

Runs entirely on your laptop — Python 3.11+, DuckDB + Parquet, CPU only, no paid APIs.

## Honest caveats

The whole point of this project is not overclaiming, so:

- **Synthetic and real results are never mixed.** Catching a *planted* defect says nothing
  about catching a *real* vendor error, and the two are always labeled separately.
- **The real stock basket is survivorship-biased** — it's 30 companies that are still listed
  today, which flatters any backtest. It demonstrates the method; it is not a market-wide claim.
- **The real reversal signal was not statistically significant** — and reporting that plainly
  is the point.
- **Free data isn't point-in-time.** Vendor prices are already adjusted and get silently
  revised by later corporate actions, so true historical reconstruction is only fully
  possible on synthetic data, where we own the adjustment history.

## Reproducibility

Every random step takes an explicit seed (nothing touches global random state), and every
stored dataset records where it came from — so any result here can be regenerated exactly.
Linted with `ruff`, tested with `pytest`, CI on Python 3.11 and 3.12.
