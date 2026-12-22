# Finding: signal reliability vs data-corruption intensity

**SYNTHETIC DATA ONLY.** A momentum signal is planted in the generator (AR(1)
returns, phi=0.15), so the clean information coefficient is positive by
construction and known to be real. These numbers quantify how a *measured* signal
responds to injected defects; they are not a claim about any real market signal or
any real vendor's error rate. Synthetic and real results are never mixed.

Reproduce exactly: `python experiments/signal_degradation.py`
(generator seed 2024, injection seed 7, 40 tickers, 2015-2023.)

## Setup

Planted momentum gives two signal-bearing features a real clean IC: `rev_1`
(negative of the last return, the sharpest AR(1) read) and `mom_20` (20-day
trailing return). Two controls, `rvol_20` and `relvol_20`, carry no planted
relationship and should stay at zero. IC is the mean daily cross-sectional Spearman
rank correlation between the predetermined feature and the contemporaneous return.
We corrupt the same clean panel at rising intensity and recompute the IC exactly as
a researcher unaware of the defects would.

Cells below are the corrupted IC and, in parentheses, the percent of the clean IC
retained.

| corruption | rev_1 | mom_20 | rvol_20 | relvol_20 |
|---|---:|---:|---:|---:|
| clean | -0.1343 (100%) | +0.0325 (100%) | +0.0016 | -0.0015 |
| stale 0.02 | -0.1295 (96%) | +0.0316 (97%) | +0.0013 | -0.0016 |
| stale 0.05 | -0.1221 (91%) | +0.0313 (96%) | +0.0009 | -0.0003 |
| stale 0.10 | -0.1128 (84%) | +0.0302 (93%) | +0.0004 | -0.0012 |
| stale 0.20 | -0.0916 (68%) | +0.0268 (83%) | -0.0007 | +0.0011 |
| stale 0.40 | -0.0570 (42%) | +0.0201 (62%) | -0.0019 | +0.0016 |
| splits x1 | -0.1341 (100%) | +0.0320 (99%) | +0.0022 | -0.0018 |
| splits x2 | -0.1337 (100%) | +0.0314 (97%) | +0.0025 | -0.0014 |
| splits x4 | -0.1338 (100%) | +0.0324 (100%) | +0.0006 | -0.0015 |
| splits x8 | -0.1324 (99%) | +0.0279 (86%) | -0.0010 | -0.0010 |
| splits x16 | -0.1316 (98%) | +0.0275 (85%) | -0.0022 | -0.0011 |

Clean `rev_1` IC = -0.1343 (t = -37.7, block-bootstrap 95% CI [-0.1418, -0.1279],
2344 days).

## Interpretation

1. **A defect's damage depends on the interaction of its statistical footprint
   with the metric's own robustness, not on the defect's severity alone.** Stale
   prints freeze a fraction of bars, injecting zero returns that dilute every day's
   cross-section: the damage grows smoothly with intensity and removes most of the
   signal by 40%. Missed splits inject a handful of large but sparse return
   outliers per ticker, and a rank-based IC crushes outliers, so even 16 cliffs per
   ticker leave the IC essentially intact.

2. **The robustness is partly a property of the chosen metric, and that cuts both
   ways.** Rank IC's indifference to the missed splits here is a strength against
   that defect, but it would be a blind spot for a desk reporting a non-robust
   Pearson IC or a raw Sharpe, both of which a single unadjusted split can wreck. A
   corollary: the apparent harmlessness of missed splits above is conditional on
   using a robust estimator, and must not be read as "missed splits do not matter."

3. **The shorter-horizon feature is the more fragile one.** `rev_1` (a one-day
   feature) loses more of its IC under stale prints than `mom_20` (a 20-day
   average), because a single frozen bar nulls a one-day feature outright while it
   is averaged down in a 20-day window. Feature horizon is a lever on defect
   sensitivity.

4. **Corruption did not manufacture signal.** The controls stay at zero throughout,
   so in this experiment the defects erode true signal rather than fabricate false
   signal. Whether an adversarially structured defect could inflate IC is a
   separate hypothesis, not tested here.

## Limits

- The planted IC and the (omitted here) long-short Sharpe are inflated relative to
  real markets: the synthetic AR(1) signal has no decay, no costs, and a clean
  cross-section. Only the *relative* degradation is the finding.
- One signal family (momentum/reversal), two defect classes, one metric. The full
  reliability surface needs more features, defects, and both robust and non-robust
  metrics side by side to make point 2 quantitative.
