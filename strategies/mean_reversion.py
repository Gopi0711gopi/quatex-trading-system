"""
QuaTeX Mean Reversion Strategy — "Rubber Band"

Catches price snapping back from Bollinger Band extremes with RSI/Stochastic confirmation.
Best in: Range-bound markets, Asian session, low-volatility pairs.
Avoid: Strong trends (ADX > 30), breakout conditions, news events.
"""

import pandas as pd
from strategies.base_strategy import BaseStrategy, Signal, Direction
from config.settings import settings

IC = settings.indicators


class MeanReversionStrategy(BaseStrategy):

    name = "RubberBand"
    description = "RSI + Bollinger Bands + Stochastic mean-reversion strategy"

    def validate_conditions(self, df: pd.DataFrame) -> bool:
        """Strategy requires ranging/low-trend conditions."""
        if len(df) < 60:
            return False
        latest = df.iloc[-1]
        # Skip if strong trend — mean reversion fails in trends
        if "ADX" in df.columns and not pd.isna(latest.get("ADX", float("nan"))):
            if latest["ADX"] > 30:
                return False
        # Skip if extreme volatility
        if latest.get("high_volatility", 0) == 1:
            return False
        return True

    def generate_signal(self, df: pd.DataFrame, asset: str = "") -> Signal:
        if not self.validate_conditions(df):
            return self._skip_signal("Market too trendy for mean reversion")

        latest = df.iloc[-1]
        reasons = []
        bullish_score = 0
        bearish_score = 0

        # ── Bollinger Band Touch (primary, weight: 3) ──
        if "BB_lower" in df.columns and "BB_upper" in df.columns:
            if latest["Close"] <= latest["BB_lower"]:
                bullish_score += 3
                reasons.append("Price at/below lower Bollinger Band")
            elif latest["Low"] <= latest["BB_lower"] and latest["Close"] > latest["BB_lower"]:
                bullish_score += 2
                reasons.append("Price wick touched lower Bollinger Band")

            if latest["Close"] >= latest["BB_upper"]:
                bearish_score += 3
                reasons.append("Price at/above upper Bollinger Band")
            elif latest["High"] >= latest["BB_upper"] and latest["Close"] < latest["BB_upper"]:
                bearish_score += 2
                reasons.append("Price wick touched upper Bollinger Band")

        # ── RSI Extreme (confirmation, weight: 2) ──
        if "RSI" in df.columns:
            rsi = latest["RSI"]
            if rsi < IC.rsi_oversold:
                bullish_score += 2
                reasons.append(f"RSI oversold ({rsi:.1f})")
            elif rsi < 40:
                bullish_score += 1
                reasons.append(f"RSI near oversold ({rsi:.1f})")

            if rsi > IC.rsi_overbought:
                bearish_score += 2
                reasons.append(f"RSI overbought ({rsi:.1f})")
            elif rsi > 60:
                bearish_score += 1
                reasons.append(f"RSI near overbought ({rsi:.1f})")

        # ── Stochastic Crossover (confirmation, weight: 2) ──
        if "STOCH_K" in df.columns and "STOCH_D" in df.columns:
            if latest.get("STOCH_bullish_cross", 0) and latest["STOCH_K"] < 20:
                bullish_score += 2
                reasons.append("Stochastic bullish cross in oversold zone")
            elif latest["STOCH_K"] < 20:
                bullish_score += 1

            if latest.get("STOCH_bearish_cross", 0) and latest["STOCH_K"] > 80:
                bearish_score += 2
                reasons.append("Stochastic bearish cross in overbought zone")
            elif latest["STOCH_K"] > 80:
                bearish_score += 1

        # ── Bollinger Squeeze (bonus, weight: 1) ──
        if latest.get("BB_squeeze", 0):
            # Squeeze = low volatility, good for mean reversion
            if bullish_score > 0:
                bullish_score += 1
            if bearish_score > 0:
                bearish_score += 1
            reasons.append("Bollinger Band squeeze (low volatility)")

        # ── Candle Rejection Pattern (bonus, weight: 1) ──
        if latest.get("pattern_hammer", 0) or latest.get("pattern_bullish_pin", 0):
            bullish_score += 1
            reasons.append("Bullish rejection candle pattern")
        if latest.get("pattern_shooting_star", 0) or latest.get("pattern_bearish_pin", 0):
            bearish_score += 1
            reasons.append("Bearish rejection candle pattern")

        # ── Decision ──
        max_possible = 8
        if bullish_score > bearish_score and bullish_score >= 4:
            confidence = min(bullish_score / max_possible, 0.90)
            return Signal(
                direction=Direction.CALL,
                confidence=confidence,
                strategy_name=self.name,
                expiry_minutes=min(3, self.get_expiry(confidence, latest.get("ATR_pct", 0.05))),
                asset=asset,
                price=latest["Close"],
                reasons=reasons,
            )
        elif bearish_score > bullish_score and bearish_score >= 4:
            confidence = min(bearish_score / max_possible, 0.90)
            return Signal(
                direction=Direction.PUT,
                confidence=confidence,
                strategy_name=self.name,
                expiry_minutes=min(3, self.get_expiry(confidence, latest.get("ATR_pct", 0.05))),
                asset=asset,
                price=latest["Close"],
                reasons=reasons,
            )
        else:
            return self._skip_signal("No clear mean-reversion setup")
