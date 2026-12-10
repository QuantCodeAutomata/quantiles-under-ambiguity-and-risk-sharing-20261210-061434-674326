"""Shared fixtures: synthetic ambiguity sets and a cached slice of market data."""

import os

import pandas as pd
import pytest
from dotenv import load_dotenv

load_dotenv()


def pytest_configure(config):
    config.addinivalue_line("markers", "market_data: needs DATALOADER_API_KEY and MASSIVE_API_KEY (live load)")


@pytest.fixture(scope="session")
def spy_slice(request) -> pd.Series:
    """Close prices of the S&P 500 proxy over two years, loaded once through data/data_loader.py."""
    if not (os.environ.get("DATALOADER_API_KEY") and os.environ.get("MASSIVE_API_KEY")):
        pytest.skip("DATALOADER_API_KEY / MASSIVE_API_KEY not set")
    from data.data_loader import CACHE_DIR, load_ohlcv  # noqa: F401

    cache = request.config.cache.mkdir("spy_slice") / "close.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)["close"]
    bars, _ = load_ohlcv(["SPY"], "2022-01-01", "2023-12-31")
    close = bars.set_index("date")["close"]
    close.to_csv(cache)
    return close
