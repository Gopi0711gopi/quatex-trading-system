"""
QuaTeX Signal Engine — Multi-strategy signal aggregation with ML voting.

Combines signals from all strategies + ML model into a final trade decision.
Requires majority agreement and minimum confidence threshold.
"""

from typing import List, Optional
from datetime import datetime

import pandas as pd

from strategies.base_strategy import Signal, Direction, BaseStrategy
from strategies.trend_following import TrendFollowingStrategy
from strategies.mean_reversion import MeanReversionStrategy
from strategies.breakout import BreakoutStrategy
from ml.model import SignalModel
from risk.risk_manager import RiskManager
from config.settings import settings
from config.logging_config import get_logger

logger = get_logger("engine")


class SignalEngine:
    """
    Multi-strategy voting system with ML confirmation.

    How it works:
        1. Each strategy independently analyzes the market and produces a Signal.
        2. ML model predicts direction probability.
        3. Voting: majority must agree on direction.
        4. Confidence: weighted average must exceed threshold (0.65).
        5. Risk manager approves/blocks the final signal.

    Usage:
        engine = SignalEngine()
        result = engine.evaluate("EURUSD=X", enriched_df)
        if result["action"] != "SKIP":
            print(f"Trade: {result['action']} with {result['confidence']:.2f} confidence")
    """

    def __init__(
        self,
        ml_model: Optional[SignalModel] = None,
        risk_manager: Optional[RiskManager] = None,
    ):
        # Initialize all strategies
        self.strategies: List[BaseStrategy] = [
            TrendFollowingStrategy(),
            MeanReversionStrategy(),
            BreakoutStrategy(),
        ]

        self.ml_model = ml_model
        self.risk_manager = risk_manager or RiskManager()

        # Confidence threshold for final signal
        self.min_confidence = 0.65

        # Strategy weights for confidence averaging
        self.strategy_weights = {
            "MomentumRider": 1.0,
            "RubberBand": 1.0,
            "VolatilitySurge": 1.0,
            "ML": 1.5,  # ML gets higher weight when available
        }

    def evaluate(
        self,
        asset: str,
        df: pd.DataFrame,
        current_time: Optional[datetime] = None,
    ) -> dict:
        """
        Run all strategies and ML model, then aggregate into a final decision.

        Args:
            asset: Asset ticker.
            df: Enriched DataFrame (indicators + patterns computed).
            current_time: Current UTC time for session filtering.

        Returns:
            Dict with: action, confidence, expiry, signals, risk_check, reasons
        """
        if current_time is None:
            current_time = datetime.utcnow()

        # ── Step 1: Collect strategy signals ──
        signals: List[Signal] = []
        for strategy in self.strategies:
            try:
                signal = strategy.generate_signal(df, asset=asset)
                signals.append(signal)
                if signal.is_actionable:
                    logger.info(
                        "  %s → %s (conf=%.2f)",
                        strategy.name, signal.direction.value, signal.confidence,
                    )
            except Exception as e:
                logger.error("Strategy %s failed: %s", strategy.name, str(e))

        # ── Step 2: ML prediction ──
        ml_signal = None
        if self.ml_model and self.ml_model.is_trained:
            try:
                prob, ml_direction = self.ml_model.predict_latest(df)
                ml_signal = Signal(
                    direction=Direction[ml_direction] if ml_direction != "SKIP" else Direction.SKIP,
                    confidence=prob,
                    strategy_name="ML",
                    asset=asset,
                    price=float(df["Close"].iloc[-1]),
                    reasons=[f"ML probability: {prob:.3f}"],
                )
                signals.append(ml_signal)
                logger.info("  ML → %s (prob=%.3f)", ml_direction, prob)
            except Exception as e:
                logger.error("ML prediction failed: %s", str(e))

        # ── Step 3: Vote on direction ──
        actionable = [s for s in signals if s.is_actionable]

        if len(actionable) == 0:
            return self._build_result("SKIP", 0.0, 0, signals, "No actionable signals")

        call_signals = [s for s in actionable if s.direction == Direction.CALL]
        put_signals = [s for s in actionable if s.direction == Direction.PUT]

        # Majority voting
        total_actionable = len(actionable)
        call_votes = len(call_signals)
        put_votes = len(put_signals)

        if call_votes > put_votes and call_votes >= 2:
            direction = "CALL"
            agreeing_signals = call_signals
        elif put_votes > call_votes and put_votes >= 2:
            direction = "PUT"
            agreeing_signals = put_signals
        else:
            return self._build_result(
                "SKIP", 0.0, 0, signals,
                f"No majority ({call_votes} CALL vs {put_votes} PUT)",
            )

        # ── Step 4: Weighted confidence ──
        weighted_conf = 0.0
        total_weight = 0.0
        for sig in agreeing_signals:
            w = self.strategy_weights.get(sig.strategy_name, 1.0)
            weighted_conf += sig.confidence * w
            total_weight += w

        final_confidence = weighted_conf / total_weight if total_weight > 0 else 0.0

        if final_confidence < self.min_confidence:
            return self._build_result(
                "SKIP", final_confidence, 0, signals,
                f"Confidence too low ({final_confidence:.2f} < {self.min_confidence})",
            )

        # ── Step 5: Expiry selection (mode of agreeing strategies) ──
        expiries = [s.expiry_minutes for s in agreeing_signals if s.expiry_minutes > 0]
        expiry = max(set(expiries), key=expiries.count) if expiries else 3

        # ── Step 6: Risk check ──
        vol_zscore = float(df["ATR_zscore"].iloc[-1]) if "ATR_zscore" in df.columns else 0.0
        can_trade, risk_reason = self.risk_manager.can_trade(
            volatility_zscore=vol_zscore,
            current_time=current_time,
        )

        if not can_trade:
            return self._build_result(
                "SKIP", final_confidence, expiry, signals,
                f"Risk blocked: {risk_reason}",
            )

        # ── Step 7: Build final result ──
        all_reasons = []
        for sig in agreeing_signals:
            all_reasons.extend(sig.reasons)

        position_size = self.risk_manager.get_position_size()

        return self._build_result(
            action=direction,
            confidence=final_confidence,
            expiry=expiry,
            signals=signals,
            reason=f"{call_votes} CALL vs {put_votes} PUT → {direction}",
            position_size=position_size,
            reasons=all_reasons,
        )

    def _build_result(
        self,
        action: str,
        confidence: float,
        expiry: int,
        signals: List[Signal],
        reason: str,
        position_size: float = 0.0,
        reasons: list = None,
    ) -> dict:
        """Build standardized result dictionary."""
        return {
            "action": action,
            "confidence": confidence,
            "expiry_minutes": expiry,
            "position_size": position_size,
            "reason": reason,
            "reasons": reasons or [],
            "signal_count": len([s for s in signals if s.is_actionable]),
            "total_strategies": len(signals),
            "signals": [
                {
                    "strategy": s.strategy_name,
                    "direction": s.direction.value,
                    "confidence": s.confidence,
                }
                for s in signals
            ],
            "timestamp": datetime.utcnow().isoformat(),
        }
