"""Signal evaluation: information coefficients, quantile portfolios, bootstrap CIs."""

from __future__ import annotations

from .signal import (
    ICResult,
    block_bootstrap_ci,
    information_coefficient,
    quantile_spread_sharpe,
)

__all__ = [
    "ICResult",
    "block_bootstrap_ci",
    "information_coefficient",
    "quantile_spread_sharpe",
]
