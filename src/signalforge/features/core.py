"""Causal feature library.

Every feature here is strictly predetermined: its value for bar t is computed from
information available no later than the close of bar t-1, enforced with an explicit
shift(1). The prediction target is the contemporaneous realized return r_t, which is
not known until bar t completes. So feature and target never share information, and
there is no look-ahead by construction. A prefix-invariance test confirms it for
each feature.

The point of the shift is not pedantry. In a backtest, a feature that peeks at the
same bar's close inflates measured predictive power with information a live strategy
could not have acted on, which is exactly the kind of self-deception this project
exists to measure.
"""

from __future__ import annotations

import polars as pl

# Rolling windows reach backward over each ticker; .over("ticker") keeps every
# window and shift inside its own asset so nothing bleeds across names.
_OVER = "ticker"


def add_log_return(df: pl.DataFrame) -> pl.DataFrame:
    """Add r_t = ln(close_t) - ln(close_{t-1}), the prediction target.

    This is contemporaneous (it includes bar t's close) and so is a target, never a
    feature. Features must be shifted relative to it.
    """

    df = df.sort([_OVER, "date"])
    return df.with_columns(
        (pl.col("close").log() - pl.col("close").log().shift(1)).over(_OVER).alias("log_return")
    )


def add_features(
    df: pl.DataFrame,
    *,
    momentum_window: int = 20,
    vol_window: int = 20,
    relvol_window: int = 20,
) -> pl.DataFrame:
    """Add the causal feature set alongside log_return.

    Features (all known strictly before bar t):
      mom_{W}     trailing sum of the last W returns through t-1 (momentum)
      rev_1       negative of the last return r_{t-1} (short-horizon reversal)
      rvol_{W}    trailing standard deviation of returns through t-1 (volatility)
      relvol_{W}  volume over its trailing-W mean through t-1 (relative volume)
    """

    df = add_log_return(df)
    r = pl.col("log_return")
    return df.with_columns(
        # rolling_sum through t, then shift(1) to end the window at t-1.
        r.rolling_sum(momentum_window).shift(1).over(_OVER).alias(f"mom_{momentum_window}"),
        (-r.shift(1)).over(_OVER).alias("rev_1"),
        r.rolling_std(vol_window, ddof=1).shift(1).over(_OVER).alias(f"rvol_{vol_window}"),
        (pl.col("volume") / pl.col("volume").rolling_mean(relvol_window))
        .shift(1)
        .over(_OVER)
        .alias(f"relvol_{relvol_window}"),
    )


def feature_columns(
    *, momentum_window: int = 20, vol_window: int = 20, relvol_window: int = 20
) -> list[str]:
    """Names of the feature columns add_features produces, for iteration."""

    return [f"mom_{momentum_window}", "rev_1", f"rvol_{vol_window}", f"relvol_{relvol_window}"]
