"""
QuaTeX Trade Logger — Trade journal with CSV persistence and statistics.

Records every trade decision for post-session analysis.
"""

import csv
from datetime import datetime
from pathlib import Path
from typing import Optional, List

import pandas as pd

from config.settings import settings
from config.logging_config import get_logger

logger = get_logger("trading")


class TradeRecord:
    """Single trade record."""

    def __init__(
        self,
        asset: str,
        direction: str,
        expiry_minutes: int,
        confidence: float,
        position_size: float,
        entry_price: float,
        strategy: str,
        result: Optional[str] = None,
        exit_price: Optional[float] = None,
        pnl: Optional[float] = None,
        reasons: Optional[list] = None,
    ):
        self.timestamp = datetime.utcnow().isoformat()
        self.asset = asset
        self.direction = direction
        self.expiry_minutes = expiry_minutes
        self.confidence = confidence
        self.position_size = position_size
        self.entry_price = entry_price
        self.exit_price = exit_price
        self.strategy = strategy
        self.result = result  # "WIN", "LOSS", or "PENDING"
        self.pnl = pnl
        self.reasons = reasons or []

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "asset": self.asset,
            "direction": self.direction,
            "expiry_minutes": self.expiry_minutes,
            "confidence": round(self.confidence, 4),
            "position_size": round(self.position_size, 2),
            "entry_price": self.entry_price,
            "exit_price": self.exit_price,
            "strategy": self.strategy,
            "result": self.result,
            "pnl": self.pnl,
            "reasons": "; ".join(self.reasons),
        }


class TradeLogger:
    """
    Persistent trade journal — logs trades to CSV and computes running stats.

    Usage:
        logger = TradeLogger()
        record = TradeRecord(asset="EURUSD=X", direction="CALL", ...)
        logger.log(record)
        stats = logger.get_statistics()
    """

    COLUMNS = [
        "timestamp", "asset", "direction", "expiry_minutes", "confidence",
        "position_size", "entry_price", "exit_price", "strategy",
        "result", "pnl", "reasons",
    ]

    def __init__(self, log_file: Optional[str] = None):
        self.log_file = Path(settings.project_root) / (
            log_file or settings.logging.trade_log_file
        )
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.trades: List[TradeRecord] = []

        # Create CSV with headers if it doesn't exist
        if not self.log_file.exists():
            with open(self.log_file, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.COLUMNS)
                writer.writeheader()

    def log(self, record: TradeRecord) -> None:
        """Log a trade record to memory and CSV file."""
        self.trades.append(record)

        with open(self.log_file, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.COLUMNS)
            writer.writerow(record.to_dict())

        logger.info(
            "TRADE LOGGED: %s %s on %s | conf=%.2f | size=$%.2f | result=%s",
            record.direction, record.asset, record.timestamp,
            record.confidence, record.position_size, record.result,
        )

    def get_dataframe(self) -> pd.DataFrame:
        """Load all trades from CSV as a DataFrame."""
        if self.log_file.exists():
            return pd.read_csv(self.log_file)
        return pd.DataFrame(columns=self.COLUMNS)

    def get_statistics(self) -> dict:
        """Compute running trade statistics."""
        df = self.get_dataframe()
        completed = df[df["result"].isin(["WIN", "LOSS"])]

        if len(completed) == 0:
            return {"total_trades": 0, "message": "No completed trades"}

        wins = (completed["result"] == "WIN").sum()
        losses = (completed["result"] == "LOSS").sum()
        total = len(completed)

        total_pnl = completed["pnl"].sum() if "pnl" in completed.columns else 0
        avg_win = completed.loc[completed["result"] == "WIN", "pnl"].mean() if wins > 0 else 0
        avg_loss = completed.loc[completed["result"] == "LOSS", "pnl"].mean() if losses > 0 else 0

        win_rate = wins / total if total > 0 else 0
        profit_factor = abs(avg_win * wins / (avg_loss * losses)) if losses > 0 and avg_loss != 0 else float("inf")
        expectancy = (win_rate * avg_win) + ((1 - win_rate) * avg_loss)

        return {
            "total_trades": total,
            "wins": int(wins),
            "losses": int(losses),
            "win_rate": round(win_rate, 4),
            "total_pnl": round(total_pnl, 2),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "profit_factor": round(profit_factor, 4),
            "expectancy": round(expectancy, 4),
        }
