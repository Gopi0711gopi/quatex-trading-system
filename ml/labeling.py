"""
QuaTeX Label Generation — Create binary classification targets.

Labels future price direction for supervised learning.
Includes noise filtering via ATR-based minimum movement threshold.
"""

import pandas as pd
import numpy as np
from config.logging_config import get_logger

logger = get_logger("ml")


def generate_labels(
    df: pd.DataFrame,
    expiry_candles: int = 3,
    min_movement_atr_ratio: float = 0.3,
    use_threshold: bool = True,
) -> pd.DataFrame:
    """
    Generate binary labels for ML training.

    Label = 1 if price goes UP after `expiry_candles` periods (CALL wins).
    Label = 0 if price goes DOWN (PUT wins).

    Args:
        df: DataFrame with at least 'Close' column (and 'ATR' for threshold).
        expiry_candles: How many candles forward to check price direction.
        min_movement_atr_ratio: Minimum price movement as fraction of ATR.
            Movements below this threshold are labeled NaN (filtered as noise).
        use_threshold: If True, filter out small/noisy movements.

    Returns:
        DataFrame with 'label' and 'future_return' columns added.
    """
    df = df.copy()

    # Future return: percentage change from current close to future close
    df["future_close"] = df["Close"].shift(-expiry_candles)
    df["future_return"] = (df["future_close"] - df["Close"]) / df["Close"]

    # Basic binary label: 1 = price went up, 0 = price went down
    df["label"] = (df["future_return"] > 0).astype(float)

    # Apply minimum movement threshold to filter noise
    if use_threshold and "ATR" in df.columns:
        threshold = df["ATR"] * min_movement_atr_ratio / df["Close"]
        noise_mask = np.abs(df["future_return"]) < threshold
        df.loc[noise_mask, "label"] = np.nan
        filtered_count = noise_mask.sum()
        logger.info(
            "Filtered %d noisy samples (%.1f%% of data) below ATR threshold",
            filtered_count,
            filtered_count / len(df) * 100,
        )

    # Drop rows where we can't compute the label (end of dataset)
    valid_labels = df["label"].notna().sum()
    total = len(df)
    balance = df["label"].mean() if valid_labels > 0 else 0.5

    logger.info(
        "Labels generated: %d valid / %d total (%.1f%% CALL, %.1f%% PUT)",
        valid_labels, total, balance * 100, (1 - balance) * 100,
    )

    return df


def get_class_balance(df: pd.DataFrame) -> dict:
    """Return class distribution statistics."""
    labels = df["label"].dropna()
    if len(labels) == 0:
        return {"total": 0, "call_pct": 0, "put_pct": 0, "ratio": 0}

    call_count = (labels == 1).sum()
    put_count = (labels == 0).sum()
    total = len(labels)

    return {
        "total": total,
        "call_count": int(call_count),
        "put_count": int(put_count),
        "call_pct": call_count / total * 100,
        "put_pct": put_count / total * 100,
        "ratio": call_count / max(put_count, 1),
    }
