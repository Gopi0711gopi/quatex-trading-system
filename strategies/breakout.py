"""
QuaTeX Breakout Strategy — "Volatility Surge"

Captures momentum bursts when price breaks support/resistance with volume.
Best in: Session opens, news releases, after tight consolidation.
Avoid: False breakouts (no volume), already extended moves.
"""

import pandas as pd
import numpy as np
from strategies.base_strategy import BaseStrategy, Signal, Direction
from config.settings import settings

IC = settings.indicators


class BreakoutStrategy(BaseStrategy):

    name = "VolatilitySurge"
    description = "ATR breakout + volume confirmation strategy"

    def validate_conditions(self, df: pd.DataFrame) -> bool:
        """Needs sufficient data and ATR available."""
        if len(df) < 60:
            return False
        latest = df.iloc[-1]
        if "ATR" not in df.columns or pd.isna(latest.get("ATR", float("nan"))):
            return False
        return True

    def generate_signal(self, df: pd.DataFrame, asset: str = "") -> Signal:
        if not self.validate_conditions(df):
            return self._skip_signal("Insufficient data for breakout analysis")

        latest = df.iloc[-1]
        reasons = []
        bullish_score = 0
        bearish_score = 0

        # ── Support/Resistance Breakout (primary, weight: 3) ──
        lookback = 20
        if len(df) >= lookback:
            recent = df.iloc[-lookback:-1]  # Exclude current candle
            resistance = recent["High"].max()
            support = recent["Low"].min()
            atr = latest["ATR"]

            # Bullish breakout: close above resistance
            if latest["Close"] > resistance:
                bullish_score += 3
                reasons.append(f"Price broke above resistance ({resistance:.5f})")
            # Bearish breakout: close below support
            elif latest["Close"] < support:
                bearish_score += 3
                reasons.append(f"Price broke below support ({support:.5f})")

        # ── Volume Confirmation (weight: 2) ──
        vol_ratio = latest.get("volume_ratio", 1.0)
        if vol_ratio > 1.5:
            if bullish_score > 0:
                bullish_score += 2
            if bearish_score > 0:
                bearish_score += 2
            reasons.append(f"Volume spike ({vol_ratio:.1f}x average)")
        elif vol_ratio < 0.8:
            # Low volume = suspicious breakout
            bullish_score = max(0, bullish_score - 1)
            bearish_score = max(0, bearish_score - 1)
            reasons.append("Low volume — possible false breakout")

        # ── Candle Strength (weight: 1) ──
        body_ratio = latest.get("body_ratio", 0)
        if body_ratio > 0.6:
            if bullish_score > 0 and latest.get("body", 0) > 0:
                bullish_score += 1
                reasons.append("Strong bullish candle body")
            elif bearish_score > 0 and latest.get("body", 0) < 0:
                bearish_score += 1
                reasons.append("Strong bearish candle body")

        # ── Prior Consolidation (weight: 2) ──
        if len(df) >= 10:
            last_5 = df.iloc[-6:-1]
            consolidation_range = last_5["High"].max() - last_5["Low"].min()
            avg_atr = df["ATR"].iloc[-20:].mean() if "ATR" in df.columns else 0

            if avg_atr > 0 and consolidation_range < avg_atr * 2:
                if bullish_score > 0:
                    bullish_score += 2
                if bearish_score > 0:
                    bearish_score += 2
                reasons.append("Prior consolidation detected (tight range)")

        # ── MACD Confirmation (weight: 1) ──
        if "MACD_hist" in df.columns:
            if latest["MACD_hist"] > 0 and bullish_score > 0:
                bullish_score += 1
                reasons.append("MACD confirms bullish momentum")
            elif latest["MACD_hist"] < 0 and bearish_score > 0:
                bearish_score += 1
                reasons.append("MACD confirms bearish momentum")

        # ── Decision ──
        max_possible = 9
        if bullish_score > bearish_score and bullish_score >= 5:
            confidence = min(bullish_score / max_possible, 0.90)
            return Signal(
                direction=Direction.CALL,
                confidence=confidence,
                strategy_name=self.name,
                expiry_minutes=min(2, self.get_expiry(confidence, latest.get("ATR_pct", 0.05))),
                asset=asset,
                price=latest["Close"],
                reasons=reasons,
            )
        elif bearish_score > bullish_score and bearish_score >= 5:
            confidence = min(bearish_score / max_possible, 0.90)
            return Signal(
                direction=Direction.PUT,
                confidence=confidence,
                strategy_name=self.name,
                expiry_minutes=min(2, self.get_expiry(confidence, latest.get("ATR_pct", 0.05))),
                asset=asset,
                price=latest["Close"],
                reasons=reasons,
            )
        else:
            return self._skip_signal("No confirmed breakout setup")
