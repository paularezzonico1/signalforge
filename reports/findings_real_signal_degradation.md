# Finding: on real data, stale prints don't erode the signal — they manufacture one

**REAL VENDOR DATA, snapshot 2026-12-25 (Yahoo Finance daily bars).** This is the
real-market counterpart to `findings_signal_degradation.md`, which used synthetic
data with a planted signal. Reproduce with `python experiments/real_signal_degradation.py`.

Panel: 30 liquid US large caps, 67,920 daily bars, 2016-01-04 .. 2024-12-31, fetched
through `signalforge.ingestion.YahooAdapter`. The corruption injected on top is ours,
with exact ground truth; the prices underneath are the market's.

## The result

Cells are the corrupted information coefficient and, in parentheses, the percent of
the clean IC retained. The clean IC here is whatever the market actually shows — it
is *not* planted, so it is small and noisy, which is the honest starting point.

```
            corruption |            rev_1 |           mom_20 || rvol_20 relvol_20
---------------------------------------------------------------------------------
          clean (real) |  +0.0084 ( 100%) |  +0.0028 ( 100%) || +0.0075 -0.0061

Stale prints (fraction of bars frozen):
            stale 0.02 |  +0.0172 ( 205%) |  +0.0015 (  55%) || +0.0080 -0.0057
            stale 0.05 |  +0.0281 ( 334%) |  -0.0003 ( -12%) || +0.0065 -0.0061
            stale 0.10 |  +0.0383 ( 454%) |  -0.0035 (-124%) || +0.0042 -0.0051
            stale 0.20 |  +0.0543 ( 645%) |  -0.0087 (-310%) || +0.0033 -0.0033
            stale 0.40 |  +0.0619 ( 735%) |  -0.0127 (-450%) || +0.0011 -0.0023

Missed splits (unadjusted cliffs per ticker, each ~33%):
             splits x1 |  +0.0087 ( 103%) |  +0.0028 (  99%) || +0.0065 -0.0061
             splits x2 |  +0.0088 ( 104%) |  -0.0008 ( -28%) || +0.0094 -0.0068
             splits x4 |  +0.0076 (  90%) |  +0.0044 ( 158%) || +0.0045 -0.0058
             splits x8 |  +0.0076 (  91%) |  +0.0019 (  67%) || +0.0058 -0.0065
            splits x16 |  +0.0079 (  94%) |  +0.0020 (  70%) || +0.0049 -0.0051

Clean rev_1 IC=+0.0084 (t=+1.4, block-bootstrap 95% CI [-0.0023, +0.0193], 2262 days).
```

## What it says

**1. In clean real large-cap data, daily reversal has no edge you can trust.** The
clean `rev_1` IC is +0.0084 with a moving-block-bootstrap 95% CI of
[-0.0023, +0.0193] — it straddles zero. Daily short-horizon reversal in liquid large
caps is, over this period, statistically indistinguishable from noise. That is the
correct, unglamorous market answer, and the whole point of reporting a real CI
instead of a point estimate.

**2. Stale prints do not erode this signal — they fabricate one.** As the fraction of
frozen bars rises, the *measured* reversal IC climbs monotonically and stays strongly
positive: +0.0172 at 2% stale, +0.0619 at 40% stale — roughly 7x the clean value, and
now far outside the clean CI. This is the classic spurious mean-reversion that stale
or non-synchronous prices inject (a frozen close followed by a catch-up move looks
exactly like "yesterday's loser bounces"). A researcher unaware their feed had stale
prints would "discover" a reversal strategy whose apparent profitability is almost
entirely a data artifact.

This is the project's thesis in its sharpest form. The synthetic experiment showed
corruption *degrading* a signal that was real by construction; real data shows the
more dangerous failure — corruption *manufacturing* a signal where essentially none
existed. The same mechanism explains the momentum column: stale prints inject
spurious negative serial correlation, which simultaneously destroys 20-day momentum
(its IC goes negative) and inflates reversal.

**3. Sparse missed splits barely move the reversal IC** (90%–104% retained), matching
the synthetic finding: a rank IC is robust to a handful of large but sparse outliers,
because ranking caps the damage any single bad print can do.

## Honest caveats

- **mom_20's retained percentages are not meaningful.** Its clean IC (+0.0028) is
  itself indistinguishable from zero, so dividing by it produces unstable ratios
  (-12%, 158%, ...). Read the momentum column as "signed level near zero," not as a
  retention curve. Only `rev_1` has a clean IC large enough to anchor the comparison —
  and even that one is not significant.
- **Yahoo data is not point-in-time.** The `quote` OHLC is split-adjusted (not
  dividend-adjusted) and is retroactively revised by later corporate actions, so the
  real splits in this panel are already absorbed. The missed-split rows therefore
  measure *our injected* unadjusted cliffs on an already-adjusted series, not vendor
  split errors in the wild. See `signalforge/ingestion/yahoo.py` for what is and is
  not claimed about the series.
- **The numbers belong to the snapshot date.** Yahoo revises history; a refetch on a
  later date will shift the third decimal. The qualitative result — stale prints
  manufacture reversal, sparse splits do not dent it — is the durable finding, not any
  single IC value.
- **This is one basket, one period, one source.** It demonstrates the instrument on
  real data; it is not a claim about the cross-section of all equities.
