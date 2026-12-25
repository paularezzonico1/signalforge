"""Ingestion: synthetic fixtures, provider adapters, and incremental pipeline."""

from __future__ import annotations

from .pipeline import IncrementalIngestor
from .providers import OHLCV_SCHEMA, ProviderAdapter, RateLimiter
from .stooq import StooqAdapter, StooqError
from .synthetic import SyntheticConfig, SyntheticOHLCVGenerator
from .yahoo import YahooAdapter, YahooError

__all__ = [
    "OHLCV_SCHEMA",
    "IncrementalIngestor",
    "ProviderAdapter",
    "RateLimiter",
    "StooqAdapter",
    "StooqError",
    "SyntheticConfig",
    "SyntheticOHLCVGenerator",
    "YahooAdapter",
    "YahooError",
]
