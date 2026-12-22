"""Seeded synthetic OHLCV fixture generator.

This is the deterministic, known-clean baseline for the corruption experiments and
the backbone every later module tests against. Its one hard property: an
incremental pull must equal the matching slice of a full pull. A generator that
drew from one shared sequential RNG stream would violate this, because the value
produced on a given day would depend on how many days were requested before it.

We avoid that by making each day's randomness a pure function of
(seed, ticker, calendar_day): the day is keyed by its absolute ordinal, never by
its position in the requested window. The cumulative price path is always
accumulated from a fixed anchor date, so a bar's price level never depends on the
query window either. Nothing here touches global numpy random state.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import polars as pl

_TRADING_DAYS_PER_YEAR = 252

# Single source of truth for the output contract, reused by generate() and the
# empty-universe path so an empty result is schema-compatible with a full one.
_OUTPUT_SCHEMA: dict[str, pl.DataType] = {
    "date": pl.Date(),
    "ticker": pl.String(),
    "open": pl.Float64(),
    "high": pl.Float64(),
    "low": pl.Float64(),
    "close": pl.Float64(),
    "volume": pl.Int64(),
}


@dataclass(frozen=True)
class SyntheticConfig:
    """Shape of the synthetic market.

    The ranges give per-ticker heterogeneity so a high-vol name behaves like a
    biotech and a low-vol name like a utility. That spread is deliberate: it is
    what later lets us test that detectors estimate "normal" per asset rather than
    from a global threshold. Defaults are plausible daily-equity values, not tuned
    to any real series, and the data is synthetic regardless.
    """

    seed: int
    # Fixed origin of every cumulative price path. Price levels are accumulated
    # from here for any window, which is what makes a window's values independent
    # of where the window starts.
    anchor_date: date = date(2015, 1, 2)
    start_price_range: tuple[float, float] = (20.0, 200.0)
    annual_drift_range: tuple[float, float] = (-0.05, 0.15)
    annual_vol_range: tuple[float, float] = (0.10, 0.60)
    base_volume_range: tuple[float, float] = (1e5, 5e6)
    # OHLC shape knobs, as fractions of the day's sigma. Cosmetic: they set how far
    # the open gaps from the prior close and how long the intraday wicks are.
    overnight_gap_frac: float = 0.5
    wick_frac: float = 0.4
    volume_noise_sigma: float = 0.3
    # How strongly volume rises with the size of the day's move. Busy days trade
    # more; this keeps volume and returns mildly coupled, as in real data.
    volume_return_coupling: float = 3.0
    # AR(1) coefficient on daily returns, the planted-alpha knob. 0.0 (default) is a
    # pure random walk with zero predictability, which keeps the null generator and
    # every Milestone 2 result byte-identical. A positive value plants momentum
    # (trailing returns predict forward returns); a negative value plants reversal.
    # The innovation variance is scaled by sqrt(1 - phi^2) so the marginal return
    # volatility stays at the per-ticker sigma regardless of phi, which means phi
    # changes predictability without changing how volatile the asset looks.
    momentum_phi: float = 0.0

    def __post_init__(self) -> None:
        if not -0.99 <= self.momentum_phi <= 0.99:
            raise ValueError(f"momentum_phi must be in [-0.99, 0.99], got {self.momentum_phi}")


def _ticker_int(ticker: str) -> int:
    """Stable 64-bit integer for a ticker string.

    We use blake2b rather than the builtin hash(), which is randomized per process
    via PYTHONHASHSEED and would make output differ across runs. Reproducibility
    forbids that.
    """

    return int.from_bytes(hashlib.blake2b(ticker.encode(), digest_size=8).digest(), "big")


def _weekday_sessions(start: date, end: date) -> list[date]:
    """Naive Mon-Fri calendar.

    Real exchange holidays and shortened sessions are deliberately not modeled
    here; they belong to normalization. The synthetic baseline is clean by its own
    definition, and keeping the calendar trivial keeps this module free of calendar
    data dependencies.
    """

    days: list[date] = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


class SyntheticOHLCVGenerator:
    """Generates deterministic OHLCV bars with window-independent values."""

    def __init__(self, config: SyntheticConfig) -> None:
        self.config = config

    def _ticker_params(self, ticker: str) -> tuple[float, float, float, float]:
        """Per-ticker S0, daily drift, daily sigma, base volume.

        Drawn from a stream keyed by (seed, ticker) with no day component, so a
        ticker's character is fixed regardless of the window requested.
        """

        cfg = self.config
        rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, _ticker_int(ticker)]))
        s0 = float(rng.uniform(*cfg.start_price_range))
        annual_drift = float(rng.uniform(*cfg.annual_drift_range))
        annual_vol = float(rng.uniform(*cfg.annual_vol_range))
        base_volume = float(rng.uniform(*cfg.base_volume_range))
        mu_daily = annual_drift / _TRADING_DAYS_PER_YEAR
        sigma_daily = annual_vol / math.sqrt(_TRADING_DAYS_PER_YEAR)
        return s0, mu_daily, sigma_daily, base_volume

    def _day_rng(self, ticker_int: int, day: date) -> np.random.Generator:
        """Independent stream for one calendar day.

        Keyed by the absolute ordinal of the day, never by its index in the
        requested window. SeedSequence.spawn would index children by position and
        silently reintroduce window dependence, so it is avoided on purpose.
        """

        ss = np.random.SeedSequence([self.config.seed, ticker_int, day.toordinal()])
        return np.random.default_rng(ss)

    def generate(self, ticker: str, start: date, end: date) -> pl.DataFrame:
        if end < start:
            raise ValueError(f"end {end} precedes start {start}")
        cfg = self.config
        if end < cfg.anchor_date:
            raise ValueError(f"end {end} precedes anchor {cfg.anchor_date}: nothing to generate")

        tint = _ticker_int(ticker)
        s0, mu_d, sigma_d, base_volume = self._ticker_params(ticker)

        # Accumulate closes from the anchor regardless of the requested start, so
        # the price level on any day is window-independent. The emitted window is
        # clamped to [anchor, end].
        sessions = _weekday_sessions(cfg.anchor_date, end)
        start_eff = max(start, cfg.anchor_date)

        phi = cfg.momentum_phi
        sigma_innov = sigma_d * math.sqrt(1.0 - phi * phi) if phi != 0.0 else sigma_d

        prev_close = s0
        prev_r = mu_d  # neutral seed for the AR recursion (unused when phi == 0)
        out_date: list[date] = []
        out_open: list[float] = []
        out_high: list[float] = []
        out_low: list[float] = []
        out_close: list[float] = []
        out_volume: list[int] = []

        for i, day in enumerate(sessions):
            rng = self._day_rng(tint, day)
            # r_t is always the first draw of the day's stream, so a day's return
            # is the same whether or not we go on to draw its intraday shape. The
            # phi == 0 branch is left exactly as the null generator so its output is
            # unchanged; the AR branch plants serial correlation from the anchor
            # forward, which is still rebuilt from the anchor and so stays
            # window-independent.
            if phi == 0.0:
                r = float(rng.normal(mu_d, sigma_d))
            else:
                z = float(rng.standard_normal())
                r = mu_d + phi * (prev_r - mu_d) + sigma_innov * z
                prev_r = r
            close = s0 if i == 0 else prev_close * math.exp(r)

            if day >= start_eff:
                gap = float(rng.normal(0.0, sigma_d * cfg.overnight_gap_frac))
                hi_w = abs(float(rng.normal(0.0, sigma_d * cfg.wick_frac)))
                lo_w = abs(float(rng.normal(0.0, sigma_d * cfg.wick_frac)))
                v_n = float(rng.normal(0.0, cfg.volume_noise_sigma))

                open_ = prev_close * math.exp(gap)
                # By construction high >= max(open, close) and low <= min(open,
                # close), so OHLC validity holds without rejection sampling.
                high = max(open_, close) * math.exp(hi_w)
                low = min(open_, close) * math.exp(-lo_w)
                volume_mean = base_volume * math.exp(v_n)
                volume = max(1, round(volume_mean * (1.0 + cfg.volume_return_coupling * abs(r))))

                out_date.append(day)
                out_open.append(open_)
                out_high.append(high)
                out_low.append(low)
                out_close.append(close)
                out_volume.append(int(volume))

            prev_close = close

        return pl.DataFrame(
            {
                "date": out_date,
                "ticker": [ticker] * len(out_date),
                "open": out_open,
                "high": out_high,
                "low": out_low,
                "close": out_close,
                "volume": out_volume,
            },
            schema=_OUTPUT_SCHEMA,
        )

    def generate_many(self, tickers: Iterable[str], start: date, end: date) -> pl.DataFrame:
        """Generate several tickers, concatenated and sorted by (ticker, date)."""

        frames: Sequence[pl.DataFrame] = [self.generate(t, start, end) for t in tickers]
        if not frames:
            # Keep the schema stable even for an empty universe, so downstream
            # scans do not have to special-case emptiness.
            return pl.DataFrame(schema=_OUTPUT_SCHEMA)
        return pl.concat(frames).sort(["ticker", "date"])
