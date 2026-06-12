"""
QuaTeX Feature Engineering — Build ML features from OHLCV + indicators.

Creates 60+ features from raw market data for the ML classification pipeline.
All features are designed to avoid look-ahead bias.
"""

import pandas as pd
import numpy as np
from config.settings import settings
from config.logging_config import get_logger

logger = get_logger("ml")
MC = settings.ml


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build complete ML feature set from enriched DataFrame.

    Expects DataFrame already processed by compute_all_indicators().
    Adds lag features, statistical features, and temporal features.

    Returns DataFrame with all feature columns (NaN rows at start dropped).
    """
    df = df.copy()
    df = add_lag_features(df)
    df = add_statistical_features(df)
    df = add_temporal_features(df)
    df = add_interaction_features(df)

    # Drop rows with NaN (warm-up period for indicators)
    initial_len = len(df)
    df = df.dropna()
    dropped = initial_len - len(df)
    logger.info("Built features: %d columns, dropped %d warm-up rows", len(df.columns), dropped)
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return list of columns suitable for ML input (exclude OHLCV and labels)."""
    exclude = {
        "Open", "High", "Low", "Close", "Volume",
        "label", "future_return", "future_close",
    }
    return [c for c in df.columns if c not in exclude and df[c].dtype in ("float64", "int64", "float32", "int32")]


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lagged values of key indicators to capture temporal dependencies."""
    lag_cols = []

    # Key indicators to lag
    for col in ["RSI", "MACD_hist", "ATR_pct", "confluence_score", "BB_pctB",
                 "return_1", "body_ratio"]:
        if col in df.columns:
            for lag in MC.lag_periods:
                lag_name = f"{col}_lag{lag}"
                df[lag_name] = df[col].shift(lag)
                lag_cols.append(lag_name)

    # Price momentum lags
    for lag in MC.lag_periods:
        df[f"close_change_lag{lag}"] = df["Close"].pct_change(lag)

    logger.debug("Added %d lag features", len(lag_cols))
    return df


def add_statistical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling statistical features across multiple windows."""
    for window in MC.feature_windows:
        prefix = f"w{window}"

        # Rolling return statistics
        returns = df["Close"].pct_change()
        df[f"{prefix}_return_mean"] = returns.rolling(window).mean()
        df[f"{prefix}_return_std"] = returns.rolling(window).std()
        df[f"{prefix}_return_skew"] = returns.rolling(window).skew()

        # Price position relative to rolling range
        rolling_high = df["High"].rolling(window).max()
        rolling_low = df["Low"].rolling(window).min()
        rolling_range = rolling_high - rolling_low
        df[f"{prefix}_price_position"] = np.where(
            rolling_range > 0,
            (df["Close"] - rolling_low) / rolling_range,
            0.5,
        )

        # Volatility ratio (current ATR vs rolling average)
        if "ATR" in df.columns:
            atr_mean = df["ATR"].rolling(window).mean()
            df[f"{prefix}_atr_ratio"] = np.where(
                atr_mean > 0, df["ATR"] / atr_mean, 1.0
            )

    return df


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time-based features (hour, day, session) to capture intraday effects."""
    if not isinstance(df.index, pd.DatetimeIndex):
        return df

    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["minute"] = df.index.minute

    # Session identifier: 0=Asian, 1=London, 2=NY, 3=London-NY overlap
    def get_session(hour):
        if 0 <= hour < 8:
            return 0  # Asian
        elif 8 <= hour < 13:
            return 1  # London
        elif 13 <= hour < 17:
            return 3  # London-NY overlap (best for trading)
        elif 17 <= hour < 22:
            return 2  # New York
        else:
            return 0  # Late night / Asian

    df["session"] = df["hour"].apply(get_session)

    # Binary: is it the preferred trading session?
    df["in_preferred_session"] = (df["session"] == 3).astype(int)

    return df


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add interaction features between indicators."""
    # RSI × MACD direction agreement
    if "RSI" in df.columns and "MACD_hist" in df.columns:
        rsi_bullish = (df["RSI"] > 50).astype(int)
        macd_bullish = (df["MACD_hist"] > 0).astype(int)
        df["rsi_macd_agree"] = (rsi_bullish == macd_bullish).astype(int)

    # Trend + momentum alignment
    if "EMA_fast_above_mid" in df.columns and "MACD_hist" in df.columns:
        df["trend_momentum_align"] = (
            df["EMA_fast_above_mid"] == (df["MACD_hist"] > 0).astype(int)
        ).astype(int)

    # Price position in Bollinger × RSI
    if "BB_pctB" in df.columns and "RSI" in df.columns:
        df["bb_rsi_product"] = df["BB_pctB"] * (df["RSI"] / 100)

    return df
