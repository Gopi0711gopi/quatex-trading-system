"""
QuaTeX Base Strategy — Abstract interface for all trading strategies.

All strategies must implement this interface to work with the signal engine.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
from datetime import datetime

import pandas as pd


class Direction(Enum):
    """Trade direction for binary options."""
    CALL = "CALL"
    PUT = "PUT"
    SKIP = "SKIP"


@dataclass
class Signal:
    """
    Trading signal produced by a strategy.

    Attributes:
        direction: CALL, PUT, or SKIP
        confidence: Probability estimate 0.0 to 1.0
        strategy_name: Which strategy generated this signal
        expiry_minutes: Recommended expiry time
        asset: Asset ticker
        price: Price at signal generation
        timestamp: When the signal was created
        reasons: Human-readable list of why this signal was generated
        metadata: Extra strategy-specific data
    """
    direction: Direction
    confidence: float
    strategy_name: str
    expiry_minutes: int = 3
    asset: str = ""
    price: float = 0.0
    timestamp: Optional[datetime] = None
    reasons: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.utcnow()
        self.confidence = max(0.0, min(1.0, self.confidence))

    @property
    def is_actionable(self) -> bool:
        """True if this is a CALL or PUT with non-zero confidence."""
        return self.direction != Direction.SKIP and self.confidence > 0

    def __repr__(self) -> str:
        return (
            f"Signal({self.direction.value} | conf={self.confidence:.2f} | "
            f"expiry={self.expiry_minutes}m | {self.strategy_name})"
        )


class BaseStrategy(ABC):
    """
    Abstract base class for all QuaTeX trading strategies.

    Subclasses must implement:
        - generate_signal(): Analyze DataFrame and return a Signal
        - validate_conditions(): Check if market conditions are suitable
    """

    name: str = "BaseStrategy"
    description: str = ""

    @abstractmethod
    def generate_signal(self, df: pd.DataFrame, asset: str = "") -> Signal:
        """
        Analyze the enriched DataFrame and produce a trading signal.

        Args:
            df: DataFrame with OHLCV + computed indicators
            asset: Asset ticker for signal metadata

        Returns:
            Signal with direction, confidence, and reasoning.
        """
        ...

    @abstractmethod
    def validate_conditions(self, df: pd.DataFrame) -> bool:
        """
        Check if market conditions are suitable for this strategy.

        Returns False if the strategy should skip this market state.
        E.g., trend-following skips in choppy markets.
        """
        ...

    def get_expiry(self, confidence: float, atr_pct: float) -> int:
        """
        Select expiry time based on confidence and volatility.

        Higher confidence + lower volatility = shorter expiry (quicker resolution).
        Lower confidence + higher volatility = longer expiry (more time to be right).
        """
        if confidence > 0.75 and atr_pct < 0.05:
            return 1  # Very confident, low vol → 1 minute
        elif confidence > 0.65:
            return 3  # Good confidence → 3 minutes
        else:
            return 5  # Moderate → 5 minutes

    def _skip_signal(self, reason: str) -> Signal:
        """Helper to create a SKIP signal with a reason."""
        return Signal(
            direction=Direction.SKIP,
            confidence=0.0,
            strategy_name=self.name,
            reasons=[reason],
        )
