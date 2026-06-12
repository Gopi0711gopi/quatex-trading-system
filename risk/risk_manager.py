"""
QuaTeX Risk Manager — Position sizing, loss limits, and session filters.

Enforces disciplined trading by blocking signals that violate risk rules.
All decisions are logged for post-trade analysis.
"""

from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional

from config.settings import settings
from config.logging_config import get_logger

logger = get_logger("risk")


@dataclass
class RiskState:
    """Tracks the current risk state for the trading session."""
    daily_pnl: float = 0.0
    trade_count: int = 0
    consecutive_losses: int = 0
    consecutive_wins: int = 0
    last_trade_time: Optional[datetime] = None
    is_stopped: bool = False
    stop_reason: str = ""
    open_trades: int = 0


class RiskManager:
    """
    Enforces risk management rules for every trade decision.

    Rules:
        1. Position sizing: Fixed % of account (default 2%)
        2. Daily loss limit: Stop at -5% of daily balance
        3. Consecutive loss protection: Pause after N consecutive losses
        4. Cooldown: Minimum time between trades
        5. Session filter: Only trade during configured hours
        6. Volatility filter: Skip in extreme volatility
        7. Max concurrent trades
    """

    def __init__(self):
        self.state = RiskState()
        self.account = settings.account
        self.trading = settings.trading
        self.starting_balance = self.account.balance
        self.daily_start_balance = self.account.balance

    def can_trade(self, volatility_zscore: float = 0.0, current_time: Optional[datetime] = None) -> tuple:
        """
        Check if a new trade is allowed under current risk rules.

        Args:
            volatility_zscore: Current ATR z-score (0 = normal, >2 = extreme)
            current_time: Current UTC time (defaults to now)

        Returns:
            (allowed: bool, reason: str)
        """
        if current_time is None:
            current_time = datetime.utcnow()
        # Normalize to tz-naive for consistent comparison
        if hasattr(current_time, 'tzinfo') and current_time.tzinfo is not None:
            current_time = current_time.replace(tzinfo=None)

        # Rule 1: Already stopped for the day
        if self.state.is_stopped:
            return False, f"Trading stopped: {self.state.stop_reason}"

        # Rule 2: Daily loss limit
        if self.state.daily_pnl <= -self.account.max_daily_loss:
            self.state.is_stopped = True
            self.state.stop_reason = (
                f"Daily loss limit reached (${self.state.daily_pnl:.2f} / "
                f"-${self.account.max_daily_loss:.2f})"
            )
            logger.warning("RISK STOP: %s", self.state.stop_reason)
            return False, self.state.stop_reason

        # Rule 3: Consecutive losses
        if self.state.consecutive_losses >= self.trading.max_consecutive_losses:
            # Enforce a 15-minute pause
            if self.state.last_trade_time:
                cooldown_end = self.state.last_trade_time + timedelta(minutes=15)
                if current_time < cooldown_end:
                    remaining = (cooldown_end - current_time).seconds
                    return False, f"Consecutive loss pause ({remaining}s remaining)"
                else:
                    # Cooldown expired, reset counter
                    self.state.consecutive_losses = 0

        # Rule 4: Cooldown between trades
        if self.state.last_trade_time:
            min_gap = timedelta(seconds=self.trading.cooldown_seconds)
            if current_time - self.state.last_trade_time < min_gap:
                remaining = (self.state.last_trade_time + min_gap - current_time).seconds
                return False, f"Cooldown active ({remaining}s remaining)"

        # Rule 5: Session filter
        hour = current_time.hour
        if not (self.trading.session_start_hour <= hour < self.trading.session_end_hour):
            return False, (
                f"Outside trading session "
                f"({self.trading.session_start_hour}:00-{self.trading.session_end_hour}:00 UTC)"
            )

        # Rule 6: Volatility filter
        if volatility_zscore > 2.0:
            return False, f"Extreme volatility (z-score={volatility_zscore:.2f})"

        # Rule 7: Max concurrent trades
        if self.state.open_trades >= self.trading.max_open_trades:
            return False, f"Max open trades reached ({self.state.open_trades})"

        return True, "OK"

    def get_position_size(self) -> float:
        """
        Calculate position size (stake) for the next trade.
        Uses fixed percentage of current balance.
        """
        current_balance = self.starting_balance + self.state.daily_pnl
        size = current_balance * (self.account.risk_per_trade_pct / 100)

        # Floor: minimum $1, ceiling: 5% of balance
        size = max(1.0, min(size, current_balance * 0.05))

        return round(size, 2)

    def record_trade_result(self, won: bool, pnl: float, timestamp: Optional[datetime] = None) -> None:
        """
        Record the outcome of a completed trade.

        Args:
            won: True if trade was profitable.
            pnl: Dollar profit/loss (positive or negative).
            timestamp: Trade time (defaults to utcnow, use for backtesting).
        """
        self.state.daily_pnl += pnl
        self.state.trade_count += 1
        ts = timestamp or datetime.utcnow()
        if hasattr(ts, 'tzinfo') and ts.tzinfo is not None:
            ts = ts.replace(tzinfo=None)
        self.state.last_trade_time = ts

        if won:
            self.state.consecutive_wins += 1
            self.state.consecutive_losses = 0
            logger.info(
                "WIN: $%.2f | Daily P&L: $%.2f | Streak: W%d",
                pnl, self.state.daily_pnl, self.state.consecutive_wins,
            )
        else:
            self.state.consecutive_losses += 1
            self.state.consecutive_wins = 0
            logger.info(
                "LOSS: $%.2f | Daily P&L: $%.2f | Streak: L%d",
                pnl, self.state.daily_pnl, self.state.consecutive_losses,
            )

    def open_trade(self) -> None:
        """Mark a trade as opened."""
        self.state.open_trades += 1

    def close_trade(self) -> None:
        """Mark a trade as closed."""
        self.state.open_trades = max(0, self.state.open_trades - 1)

    def reset_daily(self) -> None:
        """Reset daily state for a new trading day."""
        logger.info(
            "Daily reset | Final P&L: $%.2f | Trades: %d",
            self.state.daily_pnl, self.state.trade_count,
        )
        self.daily_start_balance = self.starting_balance + self.state.daily_pnl
        self.state = RiskState()

    def get_summary(self) -> dict:
        """Return current risk state as a dictionary."""
        return {
            "daily_pnl": self.state.daily_pnl,
            "trade_count": self.state.trade_count,
            "consecutive_losses": self.state.consecutive_losses,
            "consecutive_wins": self.state.consecutive_wins,
            "is_stopped": self.state.is_stopped,
            "stop_reason": self.state.stop_reason,
            "open_trades": self.state.open_trades,
            "position_size": self.get_position_size(),
            "daily_loss_limit": self.account.max_daily_loss,
            "remaining_loss_budget": self.account.max_daily_loss + self.state.daily_pnl,
        }
