"""
QuaTeX Technical Indicators — Comprehensive indicator calculations.

Uses pandas-ta for efficient indicator computation on OHLCV DataFrames.
"""

import pandas as pd
import pandas_ta as ta
import numpy as np
from config.settings import settings
from config.logging_config import get_logger

logger = get_logger("data")
IC = settings.indicators


def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all technical indicators and append them to the DataFrame."""
    df = df.copy()
    df = add_emas(df)
    df = add_sma(df)
    df = add_macd(df)
    df = add_adx(df)
    df = add_rsi(df)
    df = add_stochastic(df)
    df = add_bollinger_bands(df)
    df = add_atr(df)
    df = add_volume_indicators(df)
    df = add_price_features(df)
    df = add_confluence_score(df)
    logger.info("Computed %d indicator columns", len(df.columns) - 5)
    return df


def add_emas(df: pd.DataFrame) -> pd.DataFrame:
    """Exponential Moving Averages — fast (8), mid (21), slow (50)."""
    df[f"EMA_{IC.ema_fast}"] = ta.ema(df["Close"], length=IC.ema_fast)
    df[f"EMA_{IC.ema_mid}"] = ta.ema(df["Close"], length=IC.ema_mid)
    df[f"EMA_{IC.ema_slow}"] = ta.ema(df["Close"], length=IC.ema_slow)
    df["EMA_fast_above_mid"] = (df[f"EMA_{IC.ema_fast}"] > df[f"EMA_{IC.ema_mid}"]).astype(int)
    df["EMA_fast_above_slow"] = (df[f"EMA_{IC.ema_fast}"] > df[f"EMA_{IC.ema_slow}"]).astype(int)
    df["price_vs_EMA_fast"] = (df["Close"] - df[f"EMA_{IC.ema_fast}"]) / df["Close"] * 100
    df["price_vs_EMA_slow"] = (df["Close"] - df[f"EMA_{IC.ema_slow}"]) / df["Close"] * 100
    return df


def add_sma(df: pd.DataFrame) -> pd.DataFrame:
    """Simple Moving Averages — 20 and 50 period."""
    df["SMA_20"] = ta.sma(df["Close"], length=20)
    df["SMA_50"] = ta.sma(df["Close"], length=50)
    return df


def add_macd(df: pd.DataFrame) -> pd.DataFrame:
    """MACD — trend momentum with histogram."""
    macd = ta.macd(df["Close"], fast=IC.macd_fast, slow=IC.macd_slow, signal=IC.macd_signal)
    if macd is not None:
        df["MACD"] = macd.iloc[:, 0]
        df["MACD_hist"] = macd.iloc[:, 1]
        df["MACD_signal"] = macd.iloc[:, 2]
        df["MACD_hist_rising"] = (df["MACD_hist"] > df["MACD_hist"].shift(1)).astype(int)
    return df


def add_adx(df: pd.DataFrame) -> pd.DataFrame:
    """ADX — trend strength. Values > 25 indicate a strong trend."""
    adx = ta.adx(df["High"], df["Low"], df["Close"], length=IC.adx_period)
    if adx is not None:
        df["ADX"] = adx.iloc[:, 0]
        df["DI_plus"] = adx.iloc[:, 1]
        df["DI_minus"] = adx.iloc[:, 2]
        df["strong_trend"] = (df["ADX"] > IC.adx_trend_threshold).astype(int)
    return df


def add_rsi(df: pd.DataFrame) -> pd.DataFrame:
    """RSI — overbought/oversold detection."""
    df["RSI"] = ta.rsi(df["Close"], length=IC.rsi_period)
    df["RSI_overbought"] = (df["RSI"] > IC.rsi_overbought).astype(int)
    df["RSI_oversold"] = (df["RSI"] < IC.rsi_oversold).astype(int)
    df["RSI_slope"] = df["RSI"] - df["RSI"].shift(3)
    return df


def add_stochastic(df: pd.DataFrame) -> pd.DataFrame:
    """Stochastic Oscillator — momentum within a range."""
    stoch = ta.stoch(df["High"], df["Low"], df["Close"],
                     k=IC.stoch_k, d=IC.stoch_d, smooth_k=IC.stoch_smooth)
    if stoch is not None:
        df["STOCH_K"] = stoch.iloc[:, 0]
        df["STOCH_D"] = stoch.iloc[:, 1]
        df["STOCH_bullish_cross"] = (
            (df["STOCH_K"] > df["STOCH_D"]) &
            (df["STOCH_K"].shift(1) <= df["STOCH_D"].shift(1))
        ).astype(int)
        df["STOCH_bearish_cross"] = (
            (df["STOCH_K"] < df["STOCH_D"]) &
            (df["STOCH_K"].shift(1) >= df["STOCH_D"].shift(1))
        ).astype(int)
    return df


def add_bollinger_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Bollinger Bands — volatility envelope around SMA."""
    bb = ta.bbands(df["Close"], length=IC.bb_period, std=IC.bb_std)
    if bb is not None:
        df["BB_lower"] = bb.iloc[:, 0]
        df["BB_mid"] = bb.iloc[:, 1]
        df["BB_upper"] = bb.iloc[:, 2]
        df["BB_bandwidth"] = (df["BB_upper"] - df["BB_lower"]) / df["BB_mid"] * 100
        band_range = df["BB_upper"] - df["BB_lower"]
        df["BB_pctB"] = np.where(band_range > 0, (df["Close"] - df["BB_lower"]) / band_range, 0.5)
        df["BB_squeeze"] = (df["BB_bandwidth"] < df["BB_bandwidth"].rolling(20).mean()).astype(int)
    return df


def add_atr(df: pd.DataFrame) -> pd.DataFrame:
    """ATR — Average True Range for volatility measurement."""
    df["ATR"] = ta.atr(df["High"], df["Low"], df["Close"], length=IC.atr_period)
    df["ATR_pct"] = df["ATR"] / df["Close"] * 100
    atr_mean = df["ATR"].rolling(20).mean()
    atr_std = df["ATR"].rolling(20).std()
    df["ATR_zscore"] = np.where(atr_std > 0, (df["ATR"] - atr_mean) / atr_std, 0)
    df["high_volatility"] = (df["ATR_zscore"] > 2.0).astype(int)
    return df


def add_volume_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Volume-based indicators (if volume data is available)."""
    if "Volume" not in df.columns or df["Volume"].sum() == 0:
        df["volume_sma"] = 0
        df["volume_ratio"] = 1.0
        df["OBV"] = 0
        return df
    df["volume_sma"] = df["Volume"].rolling(IC.volume_sma_period).mean()
    df["volume_ratio"] = np.where(df["volume_sma"] > 0, df["Volume"] / df["volume_sma"], 1.0)
    obv = ta.obv(df["Close"], df["Volume"])
    if obv is not None:
        df["OBV"] = obv
    return df


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derived price features useful for both strategies and ML."""
    df["return_1"] = df["Close"].pct_change(1)
    df["return_3"] = df["Close"].pct_change(3)
    df["return_5"] = df["Close"].pct_change(5)
    df["body"] = df["Close"] - df["Open"]
    df["body_pct"] = df["body"] / df["Open"] * 100
    df["upper_shadow"] = df["High"] - df[["Open", "Close"]].max(axis=1)
    df["lower_shadow"] = df[["Open", "Close"]].min(axis=1) - df["Low"]
    df["candle_range"] = df["High"] - df["Low"]
    df["body_ratio"] = np.where(df["candle_range"] > 0, np.abs(df["body"]) / df["candle_range"], 0)
    df["bullish_candle"] = (df["Close"] > df["Open"]).astype(int)

    direction = df["bullish_candle"]
    df["consecutive_up"] = direction.groupby((direction != direction.shift()).cumsum()).cumcount() + 1
    df["consecutive_up"] = df["consecutive_up"] * direction

    direction_down = (df["Close"] < df["Open"]).astype(int)
    df["consecutive_down"] = direction_down.groupby(
        (direction_down != direction_down.shift()).cumsum()
    ).cumcount() + 1
    df["consecutive_down"] = df["consecutive_down"] * direction_down

    df["rolling_mean_20"] = df["Close"].rolling(20).mean()
    df["rolling_std_20"] = df["Close"].rolling(20).std()
    return df


def add_confluence_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Multi-indicator confluence rating (0-100).
    Score > 70: Strong bullish | Score < 30: Strong bearish | 40-60: No clear edge
    """
    bullish_points = pd.Series(0.0, index=df.index)
    total_weight = 0.0

    # Trend signals (weight: 3)
    if "EMA_fast_above_mid" in df.columns:
        bullish_points += df["EMA_fast_above_mid"] * 3.0
        total_weight += 3.0

    # Momentum signals (weight: 2)
    if "RSI" in df.columns:
        rsi_score = (df["RSI"].clip(30, 70) - 30) / 40
        bullish_points += rsi_score * 2.0
        total_weight += 2.0
    if "MACD_hist" in df.columns:
        bullish_points += (df["MACD_hist"] > 0).astype(float) * 2.0
        total_weight += 2.0
    if "STOCH_K" in df.columns:
        stoch_score = (df["STOCH_K"].clip(20, 80) - 20) / 60
        bullish_points += stoch_score * 2.0
        total_weight += 2.0

    # Price action (weight: 1)
    if "price_vs_EMA_fast" in df.columns:
        bullish_points += (df["price_vs_EMA_fast"] > 0).astype(float) * 1.0
        total_weight += 1.0
    if "bullish_candle" in df.columns:
        bullish_points += df["bullish_candle"].astype(float) * 1.0
        total_weight += 1.0

    df["confluence_score"] = (bullish_points / total_weight * 100) if total_weight > 0 else 50.0
    return df
