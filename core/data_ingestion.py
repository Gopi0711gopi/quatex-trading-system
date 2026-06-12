"""
QuaTeX Data Ingestion — Market data fetching with adapter pattern.

Provides a unified interface for fetching OHLCV data from multiple sources.
Primary adapter: yfinance for Forex, crypto, and commodity data.
Designed for easy extension to WebSocket or broker-specific feeds.
"""

import time
from abc import ABC, abstractmethod
from typing import Optional
from datetime import datetime, timedelta

import pandas as pd
import numpy as np
import yfinance as yf

from config.settings import settings
from config.logging_config import get_logger

logger = get_logger("data")


# ─── Data Models ──────────────────────────────────────────────────────────────

class MarketData:
    """
    Container for OHLCV market data with metadata.
    
    Attributes:
        df: DataFrame with columns [Open, High, Low, Close, Volume]
        asset: Asset ticker symbol
        timeframe: Candle timeframe (e.g., '5m', '1h')
        source: Data source identifier
    """

    def __init__(self, df: pd.DataFrame, asset: str, timeframe: str, source: str = "yfinance"):
        self.df = df
        self.asset = asset
        self.timeframe = timeframe
        self.source = source
        self.fetched_at = datetime.utcnow()

    @property
    def is_valid(self) -> bool:
        """Check if data is usable (has required columns and sufficient rows)."""
        required = {"Open", "High", "Low", "Close"}
        if not required.issubset(set(self.df.columns)):
            return False
        if len(self.df) < 50:  # Need at least 50 candles for most indicators
            return False
        return True

    @property
    def latest_price(self) -> float:
        """Most recent close price."""
        return float(self.df["Close"].iloc[-1])

    @property
    def candle_count(self) -> int:
        return len(self.df)

    def __repr__(self) -> str:
        return (
            f"MarketData({self.asset}, {self.timeframe}, "
            f"candles={self.candle_count}, latest={self.latest_price:.5f})"
        )


# ─── Abstract Adapter ────────────────────────────────────────────────────────

class DataAdapter(ABC):
    """Abstract base for market data sources."""

    @abstractmethod
    def fetch(
        self,
        asset: str,
        timeframe: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
        lookback_days: int = 30,
    ) -> MarketData:
        """Fetch OHLCV data for the given asset and timeframe."""
        ...

    @abstractmethod
    def get_available_assets(self) -> list:
        """Return list of supported asset tickers."""
        ...


# ─── yfinance Adapter ────────────────────────────────────────────────────────

class YFinanceAdapter(DataAdapter):
    """
    Fetch market data from Yahoo Finance via yfinance.

    Supports Forex (EURUSD=X), crypto (BTC-USD), commodities (GC=F).
    Handles retries and data validation.
    
    Note: yfinance has rate limits and may not provide 1-minute data
    beyond 7 days of history. For 5-minute data, up to 60 days is available.
    """

    # yfinance timeframe limits (max lookback in days)
    TIMEFRAME_LIMITS = {
        "1m": 7,
        "2m": 60,
        "5m": 60,
        "15m": 60,
        "30m": 60,
        "1h": 730,
        "1d": 10000,
    }

    def __init__(self, max_retries: int = 3, retry_delay: float = 2.0):
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def fetch(
        self,
        asset: str,
        timeframe: str = "5m",
        start: Optional[str] = None,
        end: Optional[str] = None,
        lookback_days: int = 30,
    ) -> MarketData:
        """
        Fetch OHLCV candle data from Yahoo Finance.

        Args:
            asset: Ticker symbol (e.g., 'EURUSD=X', 'BTC-USD')
            timeframe: Candle interval ('1m', '5m', '15m', '1h', '1d')
            start: Start date string 'YYYY-MM-DD' (optional)
            end: End date string 'YYYY-MM-DD' (optional)
            lookback_days: Days of history if start/end not specified

        Returns:
            MarketData object with validated OHLCV DataFrame.

        Raises:
            ValueError: If no data returned or data is invalid.
        """
        # Enforce yfinance lookback limits
        max_days = self.TIMEFRAME_LIMITS.get(timeframe, 30)
        lookback_days = min(lookback_days, max_days)

        if start is None:
            start = (datetime.utcnow() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        if end is None:
            end = datetime.utcnow().strftime("%Y-%m-%d")

        logger.info("Fetching %s data for %s [%s → %s]", timeframe, asset, start, end)

        df = None
        last_error = None

        for attempt in range(1, self.max_retries + 1):
            try:
                ticker = yf.Ticker(asset)
                df = ticker.history(
                    interval=timeframe,
                    start=start,
                    end=end,
                    auto_adjust=True,
                )

                if df is not None and len(df) > 0:
                    break

            except Exception as e:
                last_error = e
                logger.warning(
                    "Fetch attempt %d/%d failed for %s: %s",
                    attempt, self.max_retries, asset, str(e),
                )
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * attempt)  # Exponential backoff

        if df is None or len(df) == 0:
            raise ValueError(
                f"Failed to fetch data for {asset} after {self.max_retries} attempts. "
                f"Last error: {last_error}"
            )

        # Clean and validate
        df = self._clean_data(df)

        market_data = MarketData(df=df, asset=asset, timeframe=timeframe, source="yfinance")
        logger.info(
            "Fetched %d candles for %s (latest: %.5f)",
            market_data.candle_count, asset, market_data.latest_price,
        )

        return market_data

    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and validate raw OHLCV data.

        - Ensures required columns exist
        - Drops rows with NaN in OHLC columns
        - Forward-fills small gaps in volume
        - Removes duplicate timestamps
        - Sorts by index
        """
        # Standardize column names
        rename_map = {
            "open": "Open", "high": "High", "low": "Low",
            "close": "Close", "volume": "Volume",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

        # Ensure required columns
        required = ["Open", "High", "Low", "Close"]
        for col in required:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

        # Add Volume column if missing (common for Forex)
        if "Volume" not in df.columns:
            df["Volume"] = 0

        # Remove rows where OHLC is NaN
        df = df.dropna(subset=required)

        # Remove duplicate timestamps
        df = df[~df.index.duplicated(keep="first")]

        # Sort by time
        df = df.sort_index()

        # Forward-fill small volume gaps
        df["Volume"] = df["Volume"].fillna(0)

        # Remove the extra columns yfinance sometimes adds
        keep_cols = ["Open", "High", "Low", "Close", "Volume"]
        df = df[[c for c in keep_cols if c in df.columns]]

        return df

    def get_available_assets(self) -> list:
        """Return the configured list of tradeable assets."""
        return settings.trading.assets


# ─── Data Provider (Facade) ──────────────────────────────────────────────────

class MarketDataProvider:
    """
    High-level facade for market data access.

    Uses the adapter pattern so the data source can be swapped
    (e.g., from yfinance to a WebSocket feed) without changing
    downstream code.

    Usage:
        provider = MarketDataProvider()
        data = provider.get_data("EURUSD=X", timeframe="5m", lookback_days=30)
        print(data.df.tail())
    """

    def __init__(self, adapter: Optional[DataAdapter] = None):
        self.adapter = adapter or YFinanceAdapter()

    def get_data(
        self,
        asset: Optional[str] = None,
        timeframe: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        lookback_days: int = 30,
    ) -> MarketData:
        """
        Fetch market data using the configured adapter.

        Args:
            asset: Ticker symbol (defaults to settings.trading.default_asset)
            timeframe: Candle interval (defaults to settings.trading.default_timeframe)
            start: Start date 'YYYY-MM-DD'
            end: End date 'YYYY-MM-DD'
            lookback_days: Days of history

        Returns:
            MarketData with validated OHLCV DataFrame.
        """
        asset = asset or settings.trading.default_asset
        timeframe = timeframe or settings.trading.default_timeframe

        return self.adapter.fetch(
            asset=asset,
            timeframe=timeframe,
            start=start,
            end=end,
            lookback_days=lookback_days,
        )

    def get_multiple(
        self,
        assets: Optional[list] = None,
        timeframe: Optional[str] = None,
        lookback_days: int = 30,
    ) -> dict:
        """
        Fetch data for multiple assets.

        Returns:
            Dict mapping asset ticker to MarketData object.
            Failed fetches are logged and skipped.
        """
        assets = assets or settings.trading.assets
        timeframe = timeframe or settings.trading.default_timeframe
        results = {}

        for asset in assets:
            try:
                results[asset] = self.get_data(
                    asset=asset, timeframe=timeframe, lookback_days=lookback_days
                )
            except Exception as e:
                logger.error("Failed to fetch %s: %s", asset, str(e))

        logger.info("Fetched data for %d/%d assets", len(results), len(assets))
        return results

    def get_available_assets(self) -> list:
        """Return list of supported assets from the adapter."""
        return self.adapter.get_available_assets()
