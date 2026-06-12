"""
QuaTeX Candle Patterns — Candlestick pattern recognition.

Identifies key reversal and continuation patterns from OHLCV data.
Each pattern returns a strength score and direction signal.
"""

import pandas as pd
import numpy as np
from config.logging_config import get_logger

logger = get_logger("data")


def detect_all_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Detect all candlestick patterns and add columns to DataFrame."""
    df = df.copy()
    df = detect_doji(df)
    df = detect_hammer(df)
    df = detect_engulfing(df)
    df = detect_pin_bar(df)
    df = detect_inside_bar(df)
    df = detect_morning_evening_star(df)
    df = compute_pattern_score(df)
    return df


def _candle_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Pre-compute common candle measurements."""
    if "candle_range" not in df.columns:
        df["candle_range"] = df["High"] - df["Low"]
    if "body" not in df.columns:
        df["body"] = df["Close"] - df["Open"]
    if "body_abs" not in df.columns:
        df["body_abs"] = np.abs(df["body"])
    if "upper_shadow" not in df.columns:
        df["upper_shadow"] = df["High"] - df[["Open", "Close"]].max(axis=1)
    if "lower_shadow" not in df.columns:
        df["lower_shadow"] = df[["Open", "Close"]].min(axis=1) - df["Low"]
    return df


def detect_doji(df: pd.DataFrame) -> pd.DataFrame:
    """Doji — body is < 10% of total range. Signals indecision."""
    df = _candle_metrics(df)
    df["pattern_doji"] = np.where(
        (df["candle_range"] > 0) & (df["body_abs"] / df["candle_range"] < 0.1),
        1, 0
    )
    return df


def detect_hammer(df: pd.DataFrame) -> pd.DataFrame:
    """Hammer (bullish) / Shooting Star (bearish) — long shadow patterns."""
    df = _candle_metrics(df)
    # Hammer: small body at top, long lower shadow (>= 2x body)
    df["pattern_hammer"] = np.where(
        (df["lower_shadow"] >= 2 * df["body_abs"]) &
        (df["upper_shadow"] < df["body_abs"]) &
        (df["candle_range"] > 0),
        1, 0
    )
    # Shooting star: small body at bottom, long upper shadow
    df["pattern_shooting_star"] = np.where(
        (df["upper_shadow"] >= 2 * df["body_abs"]) &
        (df["lower_shadow"] < df["body_abs"]) &
        (df["candle_range"] > 0),
        1, 0
    )
    return df


def detect_engulfing(df: pd.DataFrame) -> pd.DataFrame:
    """Engulfing patterns — current candle completely engulfs previous."""
    df = _candle_metrics(df)
    prev_body = df["body"].shift(1)
    prev_body_abs = df["body_abs"].shift(1)

    # Bullish engulfing: prev bearish, current bullish and larger
    df["pattern_bullish_engulfing"] = np.where(
        (prev_body < 0) & (df["body"] > 0) & (df["body_abs"] > prev_body_abs),
        1, 0
    )
    # Bearish engulfing: prev bullish, current bearish and larger
    df["pattern_bearish_engulfing"] = np.where(
        (prev_body > 0) & (df["body"] < 0) & (df["body_abs"] > prev_body_abs),
        1, 0
    )
    return df


def detect_pin_bar(df: pd.DataFrame) -> pd.DataFrame:
    """Pin Bar — strong rejection candle with body in one third of range."""
    df = _candle_metrics(df)
    # Bullish pin bar: long lower wick, body in upper third
    body_top = df[["Open", "Close"]].max(axis=1)
    body_bottom = df[["Open", "Close"]].min(axis=1)

    upper_third = df["Low"] + df["candle_range"] * 0.67
    lower_third = df["Low"] + df["candle_range"] * 0.33

    df["pattern_bullish_pin"] = np.where(
        (body_bottom >= upper_third) & (df["candle_range"] > 0) &
        (df["lower_shadow"] >= 2 * df["body_abs"]),
        1, 0
    )
    df["pattern_bearish_pin"] = np.where(
        (body_top <= lower_third) & (df["candle_range"] > 0) &
        (df["upper_shadow"] >= 2 * df["body_abs"]),
        1, 0
    )
    return df


def detect_inside_bar(df: pd.DataFrame) -> pd.DataFrame:
    """Inside Bar — current candle range is within previous candle range."""
    df["pattern_inside_bar"] = np.where(
        (df["High"] <= df["High"].shift(1)) & (df["Low"] >= df["Low"].shift(1)),
        1, 0
    )
    return df


def detect_morning_evening_star(df: pd.DataFrame) -> pd.DataFrame:
    """Morning Star (bullish) / Evening Star (bearish) — 3-candle reversal."""
    df = _candle_metrics(df)
    body_1 = df["body"].shift(2)
    body_abs_1 = df["body_abs"].shift(2)
    body_abs_2 = df["body_abs"].shift(1)
    body_3 = df["body"]
    body_abs_3 = df["body_abs"]
    avg_range = df["candle_range"].rolling(10).mean()

    # Morning star: large bearish → small body → large bullish
    df["pattern_morning_star"] = np.where(
        (body_1 < 0) & (body_abs_1 > avg_range * 0.5) &
        (body_abs_2 < avg_range * 0.3) &
        (body_3 > 0) & (body_abs_3 > avg_range * 0.5),
        1, 0
    )
    # Evening star: large bullish → small body → large bearish
    df["pattern_evening_star"] = np.where(
        (body_1 > 0) & (body_abs_1 > avg_range * 0.5) &
        (body_abs_2 < avg_range * 0.3) &
        (body_3 < 0) & (body_abs_3 > avg_range * 0.5),
        1, 0
    )
    return df


def compute_pattern_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate pattern signals into a single directional score.
    Positive = bullish patterns present, Negative = bearish patterns present.
    Range: roughly -5 to +5.
    """
    bullish = (
        df.get("pattern_hammer", 0) * 2 +
        df.get("pattern_bullish_engulfing", 0) * 3 +
        df.get("pattern_bullish_pin", 0) * 2 +
        df.get("pattern_morning_star", 0) * 3
    )
    bearish = (
        df.get("pattern_shooting_star", 0) * 2 +
        df.get("pattern_bearish_engulfing", 0) * 3 +
        df.get("pattern_bearish_pin", 0) * 2 +
        df.get("pattern_evening_star", 0) * 3
    )
    df["pattern_score"] = bullish - bearish
    return df
