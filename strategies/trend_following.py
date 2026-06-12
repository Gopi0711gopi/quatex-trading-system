"""
QuaTeX Trend Following Strategy — "Momentum Rider"

Catches trending moves using EMA crossovers confirmed by MACD and ADX.
Best in: London-NY overlap, trending pairs (EUR/USD, GBP/USD).
Avoid: Choppy/ranging markets (ADX < 20), RSI extremes.
"""

import pandas as pd
from strategies.base_strategy import BaseStrategy, Signal, Direction
from config.settings import settings

IC = settings.indicators


class TrendFollowingStrategy(BaseStrategy):

    name = "MomentumRider"
    description = "EMA crossover + MACD + ADX trend-following strategy"

    def validate_conditions(self, df: pd.DataFrame) -> bool:
        """Strategy requires a trending market (ADX > 20) and sufficient data."""
        if len(df) < 60:
            return False
        latest = df.iloc[-1]
        # Need ADX data and minimum trend strength
        if "ADX" in df.columns and not pd.isna(latest.get("ADX", float("nan"))):
            if latest["ADX"] < 20:
                return False
        # Skip if extreme volatility
        if latest.get("high_volatility", 0) == 1:
            return False
        return True

    def generate_signal(self, df: pd.DataFrame, asset: str = "") -> Signal:
        if not self.validate_conditions(df):
            return self._skip_signal("Market conditions not suitable for trend strategy")

        latest = df.iloc[-1]
        prev = df.iloc[-2]
        reasons = []
        bullish_score = 0
        bearish_score = 0

        # ── EMA Crossover (primary signal, weight: 3) ──
        ema_fast_col = f"EMA_{IC.ema_fast}"
        ema_mid_col = f"EMA_{IC.ema_mid}"

        if ema_fast_col in df.columns and ema_mid_col in df.columns:
            # Bullish crossover: fast crosses above mid
            if (latest[ema_fast_col] > latest[ema_mid_col] and
                    prev[ema_fast_col] <= prev[ema_mid_col]):
                bullish_score += 3
                reasons.append(f"EMA({IC.ema_fast}) crossed above EMA({IC.ema_mid})")
            # Already above = continuation
            elif latest[ema_fast_col] > latest[ema_mid_col]:
                bullish_score += 1
                reasons.append(f"EMA({IC.ema_fast}) above EMA({IC.ema_mid})")

            # Bearish crossover
            if (latest[ema_fast_col] < latest[ema_mid_col] and
                    prev[ema_fast_col] >= prev[ema_mid_col]):
                bearish_score += 3
                reasons.append(f"EMA({IC.ema_fast}) crossed below EMA({IC.ema_mid})")
            elif latest[ema_fast_col] < latest[ema_mid_col]:
                bearish_score += 1
                reasons.append(f"EMA({IC.ema_fast}) below EMA({IC.ema_mid})")

        # ── MACD Confirmation (weight: 2) ──
        if "MACD_hist" in df.columns:
            if latest["MACD_hist"] > 0 and latest.get("MACD_hist_rising", 0):
                bullish_score += 2
                reasons.append("MACD histogram positive and rising")
            elif latest["MACD_hist"] < 0 and not latest.get("MACD_hist_rising", 1):
                bearish_score += 2
                reasons.append("MACD histogram negative and falling")

        # ── ADX Trend Strength (weight: 2) ──
        if "ADX" in df.columns:
            adx_val = latest["ADX"]
            if adx_val > 30:
                # Strong trend — boost the dominant direction
                if bullish_score > bearish_score:
                    bullish_score += 2
                elif bearish_score > bullish_score:
                    bearish_score += 2
                reasons.append(f"Strong trend (ADX={adx_val:.1f})")

        # ── RSI Filter (weight: 1) ──
        if "RSI" in df.columns:
            rsi = latest["RSI"]
            # For CALL: RSI should be 40-70 (not overbought)
            if 40 <= rsi <= 70:
                bullish_score += 1
            # For PUT: RSI should be 30-60 (not oversold)
            if 30 <= rsi <= 60:
                bearish_score += 1
            # Extreme RSI = warning
            if rsi > 80:
                bullish_score -= 2
                reasons.append(f"RSI overbought warning ({rsi:.1f})")
            elif rsi < 20:
                bearish_score -= 2
                reasons.append(f"RSI oversold warning ({rsi:.1f})")

        # ── Price vs EMA(50) (weight: 1) ──
        ema_slow_col = f"EMA_{IC.ema_slow}"
        if ema_slow_col in df.columns:
            if latest["Close"] > latest[ema_slow_col]:
                bullish_score += 1
                reasons.append(f"Price above EMA({IC.ema_slow})")
            else:
                bearish_score += 1
                reasons.append(f"Price below EMA({IC.ema_slow})")

        # ── Decision ──
        max_possible = 9  # Maximum score achievable
        if bullish_score > bearish_score and bullish_score >= 4:
            confidence = min(bullish_score / max_possible, 0.95)
            atr_pct = latest.get("ATR_pct", 0.05)
            return Signal(
                direction=Direction.CALL,
                confidence=confidence,
                strategy_name=self.name,
                expiry_minutes=self.get_expiry(confidence, atr_pct),
                asset=asset,
                price=latest["Close"],
                reasons=reasons,
                metadata={"bullish_score": bullish_score, "bearish_score": bearish_score},
            )
        elif bearish_score > bullish_score and bearish_score >= 4:
            confidence = min(bearish_score / max_possible, 0.95)
            atr_pct = latest.get("ATR_pct", 0.05)
            return Signal(
                direction=Direction.PUT,
                confidence=confidence,
                strategy_name=self.name,
                expiry_minutes=self.get_expiry(confidence, atr_pct),
                asset=asset,
                price=latest["Close"],
                reasons=reasons,
                metadata={"bullish_score": bullish_score, "bearish_score": bearish_score},
            )
        else:
            return self._skip_signal("Insufficient trend conviction")
