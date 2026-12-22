# Finding: detection sensitivity to missed-split magnitude

**SYNTHETIC DATA ONLY.** Every number here is from the seeded synthetic fixture
generator. It measures how a detector responds to a *known, injected* defect. It
says nothing about catching real vendor errors, and must not be combined with any
real-data conclusion.

Reproduce exactly: `python experiments/missed_split_sensitivity.py`
(generator seed 2024, injection seed 1, 60 tickers, 2014-2023, window 60,
threshold 5.0 robust sigmas.)

## Setup

Clean baseline: 140,760 synthetic daily bars across 60 tickers with heterogeneous
volatility. One missed-split cliff is injected per ticker (the whole price tail
from a random date is scaled by `exp(-|log_ratio|)`, leaving every intra-tail
return unchanged so exactly one return is corrupted). The rolling robust-MAD return
detector scores each bar's log return against the trailing 60-return median and MAD
of that same asset, flagging robust-z above 5.

## Result

| \|log_ratio\| | approx move | defects | TP | FP | FN | precision | recall | F1 | FPR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 2.0% | 60 | 0 | 8 | 60 | 0.000 | 0.000 | n/a | 0.00006 |
| 0.03 | 3.0% | 60 | 2 | 8 | 58 | 0.200 | 0.033 | 0.057 | 0.00006 |
| 0.05 | 4.9% | 60 | 9 | 8 | 51 | 0.529 | 0.150 | 0.234 | 0.00006 |
| 0.08 | 7.7% | 60 | 17 | 8 | 43 | 0.680 | 0.283 | 0.400 | 0.00006 |
| 0.12 | 11.3% | 60 | 34 | 8 | 26 | 0.810 | 0.567 | 0.667 | 0.00006 |
| 0.20 | 18.1% | 60 | 56 | 8 | 4 | 0.875 | 0.933 | 0.903 | 0.00006 |
| 0.35 | 29.5% | 60 | 59 | 8 | 1 | 0.881 | 0.983 | 0.929 | 0.00006 |
| 0.69 | 49.8% | 60 | 59 | 8 | 1 | 0.881 | 0.983 | 0.929 | 0.00006 |

## Interpretation

1. **Recall is a smooth function of magnitude relative to per-asset volatility, not
   of magnitude alone.** A 5% cliff is caught in a quiet name (where 5% is many
   robust sigmas) and missed in a volatile one (where it is barely more than one).
   This is why "normal" must be estimated per asset: a single global threshold
   would either drown quiet-name defects or flag every routine move of a wild name.

2. **Precision is capped by a clean-data false-positive floor.** The 8 false
   positives are constant across every intensity because they are not caused by the
   injection at all: they are genuine extreme moves in the clean series that exceed
   5 robust sigmas. The detector structurally cannot separate a real extreme move
   from an injected one at the margin. Precision rises with magnitude only because
   the true-positive count grows against that fixed FP floor. This is the project's
   central claim made measurable: a chunk of any "detection" is the irreducible
   overlap between real structure and defect.

3. **Recall plateaus at 59/60, not 60/60, even for a 2:1 split.** Roughly one split
   per run lands inside the detector's 60-bar warm-up window, where no verdict is
   possible because there is not yet enough past history and using the future is
   forbidden. This is the honest, quantified cost of the no-look-ahead rule.

## Limits and next steps

- A single detector and a single defect class. The sensitivity surface should be
  filled in across defect types (stale, timestamp shift, volume unit error,
  provider bias) and detectors.
- The warm-up miss and the FP floor are detector properties, not data properties.
  A reversal-aware or corporate-actions-aware rule would move the FP floor; that is
  a hypothesis to test, not a claim.
