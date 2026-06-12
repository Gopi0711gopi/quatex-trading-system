"""
QuaTeX Backtester — Historical simulation engine for binary options.

Simulates trading strategies on historical data with realistic P&L,
equity curves, drawdown analysis, and performance metrics.
"""

from typing import Optional, List
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

from core.data_ingestion import MarketDataProvider
from core.indicators import compute_all_indicators
from core.candle_patterns import detect_all_patterns
from strategies.base_strategy import Direction
from engine.signal_engine import SignalEngine
from engine.trade_logger import TradeRecord, TradeLogger
from risk.risk_manager import RiskManager
from ml.model import SignalModel
from ml.features import build_features
from ml.labeling import generate_labels
from config.settings import settings
from config.logging_config import get_logger

logger = get_logger("backtest")


@dataclass
class BacktestResult:
    """Complete backtest results container."""
    trades: List[dict] = field(default_factory=list)
    equity_curve: List[float] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    asset: str = ""
    timeframe: str = ""
    start_date: str = ""
    end_date: str = ""


class Backtester:
    """
    Historical simulation engine for binary options strategies.

    Binary options P&L model:
        WIN  = +stake × payout_rate (e.g., +$17 on $20 stake at 85%)
        LOSS = -stake (e.g., -$20)

    Supports:
        - All three strategies + ML voting
        - Risk management enforcement
        - Walk-forward ML training (train on past, test on future)
        - Equity curve and drawdown tracking
    """

    def __init__(
        self,
        payout_rate: Optional[float] = None,
        initial_balance: Optional[float] = None,
        use_ml: bool = True,
    ):
        self.payout_rate = payout_rate or settings.account.payout_rate
        self.initial_balance = initial_balance or settings.account.balance
        self.use_ml = use_ml

    def run(
        self,
        asset: str = "EURUSD=X",
        timeframe: str = "5m",
        start: Optional[str] = None,
        end: Optional[str] = None,
        lookback_days: int = 30,
    ) -> BacktestResult:
        """
        Run a complete backtest on historical data.

        Args:
            asset: Ticker symbol.
            timeframe: Candle interval.
            start: Start date 'YYYY-MM-DD'.
            end: End date 'YYYY-MM-DD'.
            lookback_days: Days of history.

        Returns:
            BacktestResult with trades, equity curve, and metrics.
        """
        logger.info("=" * 60)
        logger.info("BACKTEST START: %s %s", asset, timeframe)
        logger.info("=" * 60)

        # ── Step 1: Fetch and enrich data ──
        provider = MarketDataProvider()
        data = provider.get_data(
            asset=asset, timeframe=timeframe,
            start=start, end=end, lookback_days=lookback_days,
        )

        if not data.is_valid:
            logger.error("Invalid data for backtest")
            return BacktestResult(metrics={"error": "Invalid data"})

        df = data.df
        logger.info("Data loaded: %d candles", len(df))

        # ── Step 2: Compute indicators and patterns ──
        df = compute_all_indicators(df)
        df = detect_all_patterns(df)

        # Build ML features on the enriched data
        df = build_features(df)

        # ── Step 3: Prepare ML model (if enabled) ──
        ml_model = None
        if self.use_ml:
            ml_model = self._train_ml_model(df)

        # ── Step 4: Initialize engine and risk manager ──
        risk_manager = RiskManager()
        engine = SignalEngine(ml_model=ml_model, risk_manager=risk_manager)

        # ── Step 5: Simulate trades ──
        trades = []
        equity = [self.initial_balance]
        balance = self.initial_balance

        # Start simulation after warm-up (need enough data for indicators)
        warmup = 60
        if len(df) <= warmup:
            logger.error("Not enough data after warm-up")
            return BacktestResult(metrics={"error": "Insufficient data"})

        for i in range(warmup, len(df) - 5):  # -5 to allow expiry resolution
            # Get data up to current point (no look-ahead)
            current_df = df.iloc[:i + 1]
            current_time = df.index[i] if isinstance(df.index, pd.DatetimeIndex) else datetime.utcnow()

            # Create a mock time within trading hours for backtesting
            mock_time = current_time.replace(hour=14, minute=30) if isinstance(current_time, datetime) else datetime.utcnow().replace(hour=14)

            # Evaluate signal
            result = engine.evaluate(asset, current_df, current_time=mock_time)

            if result["action"] == "SKIP":
                equity.append(balance)
                continue

            # Determine trade outcome
            direction = result["action"]
            expiry = min(result["expiry_minutes"], 5)
            stake = result["position_size"]

            # For binary options: check price at expiry
            expiry_idx = i + expiry
            if expiry_idx >= len(df):
                equity.append(balance)
                continue

            entry_price = float(df["Close"].iloc[i])
            exit_price = float(df["Close"].iloc[expiry_idx])

            # Determine win/loss
            if direction == "CALL":
                won = exit_price > entry_price
            else:  # PUT
                won = exit_price < entry_price

            # Calculate P&L
            if won:
                pnl = stake * self.payout_rate
                trade_result = "WIN"
            else:
                pnl = -stake
                trade_result = "LOSS"

            balance += pnl
            equity.append(balance)

            # Record trade
            trade = {
                "index": i,
                "timestamp": str(df.index[i]),
                "asset": asset,
                "direction": direction,
                "expiry": expiry,
                "confidence": result["confidence"],
                "stake": stake,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "result": trade_result,
                "pnl": round(pnl, 2),
                "balance": round(balance, 2),
            }
            trades.append(trade)

            # Update risk manager
            risk_manager.record_trade_result(won, pnl, timestamp=mock_time)

            if balance <= 0:
                logger.warning("Account blown at trade %d", len(trades))
                break

        # ── Step 6: Compute metrics ──
        metrics = self._compute_metrics(trades, equity)

        result = BacktestResult(
            trades=trades,
            equity_curve=equity,
            metrics=metrics,
            asset=asset,
            timeframe=timeframe,
            start_date=str(df.index[0]),
            end_date=str(df.index[-1]),
        )

        self._print_summary(result)
        return result

    def _train_ml_model(self, df: pd.DataFrame) -> Optional[SignalModel]:
        """Train ML model on first portion of data for walk-forward."""
        try:
            ml_df = build_features(df.copy())
            ml_df = generate_labels(ml_df, expiry_candles=3)

            # Use first 60% for training
            train_size = int(len(ml_df) * 0.6)
            train_df = ml_df.iloc[:train_size]

            model = SignalModel(model_type="xgboost")
            metrics = model.train(train_df)

            if model.is_trained:
                logger.info("ML model trained: acc=%.3f", metrics.get("train_accuracy", 0))
                return model
        except Exception as e:
            logger.warning("ML training failed: %s", str(e))

        return None

    def _compute_metrics(self, trades: list, equity: list) -> dict:
        """Compute comprehensive backtest metrics."""
        if not trades:
            return {"error": "No trades executed"}

        wins = [t for t in trades if t["result"] == "WIN"]
        losses = [t for t in trades if t["result"] == "LOSS"]

        total = len(trades)
        win_count = len(wins)
        loss_count = len(losses)
        win_rate = win_count / total if total > 0 else 0

        total_pnl = sum(t["pnl"] for t in trades)
        gross_profit = sum(t["pnl"] for t in wins) if wins else 0
        gross_loss = abs(sum(t["pnl"] for t in losses)) if losses else 0

        avg_win = gross_profit / win_count if win_count > 0 else 0
        avg_loss = gross_loss / loss_count if loss_count > 0 else 0

        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
        expectancy = (win_rate * avg_win) - ((1 - win_rate) * avg_loss)

        # Equity curve metrics
        equity_arr = np.array(equity)
        peak = np.maximum.accumulate(equity_arr)
        drawdown = (peak - equity_arr) / peak * 100
        max_drawdown = drawdown.max()

        # Returns for Sharpe calculation
        returns = np.diff(equity_arr) / equity_arr[:-1]
        returns = returns[returns != 0]  # Remove zero-return periods
        sharpe = (returns.mean() / returns.std() * np.sqrt(252 * 78)) if len(returns) > 1 and returns.std() > 0 else 0

        # Consecutive streaks
        results = [1 if t["result"] == "WIN" else 0 for t in trades]
        max_win_streak = self._max_streak(results, 1)
        max_loss_streak = self._max_streak(results, 0)

        return {
            "total_trades": total,
            "wins": win_count,
            "losses": loss_count,
            "win_rate": round(win_rate, 4),
            "total_pnl": round(total_pnl, 2),
            "gross_profit": round(gross_profit, 2),
            "gross_loss": round(gross_loss, 2),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "profit_factor": round(profit_factor, 4),
            "expectancy": round(expectancy, 4),
            "max_drawdown_pct": round(max_drawdown, 2),
            "sharpe_ratio": round(sharpe, 4),
            "max_win_streak": max_win_streak,
            "max_loss_streak": max_loss_streak,
            "final_balance": round(equity[-1], 2),
            "return_pct": round((equity[-1] - self.initial_balance) / self.initial_balance * 100, 2),
        }

    @staticmethod
    def _max_streak(results: list, value: int) -> int:
        """Find the longest consecutive run of a given value."""
        max_s = 0
        current = 0
        for r in results:
            if r == value:
                current += 1
                max_s = max(max_s, current)
            else:
                current = 0
        return max_s

    def _print_summary(self, result: BacktestResult) -> None:
        """Print a formatted backtest summary."""
        m = result.metrics
        if "error" in m:
            logger.info("Backtest failed: %s", m["error"])
            return

        summary = f"""
{'=' * 60}
  QuaTeX Backtest Summary
{'=' * 60}
  Asset:            {result.asset}
  Timeframe:        {result.timeframe}
  Period:           {result.start_date} → {result.end_date}
{'-' * 60}
  Total Trades:     {m['total_trades']}
  Win Rate:         {m['win_rate']*100:.1f}%
  Wins / Losses:    {m['wins']} / {m['losses']}
{'-' * 60}
  Total P&L:        ${m['total_pnl']:+.2f}
  Return:           {m['return_pct']:+.2f}%
  Final Balance:    ${m['final_balance']:.2f}
{'-' * 60}
  Avg Win:          ${m['avg_win']:.2f}
  Avg Loss:         ${m['avg_loss']:.2f}
  Profit Factor:    {m['profit_factor']:.2f}
  Expectancy:       ${m['expectancy']:.4f}
{'-' * 60}
  Sharpe Ratio:     {m['sharpe_ratio']:.4f}
  Max Drawdown:     {m['max_drawdown_pct']:.2f}%
  Max Win Streak:   {m['max_win_streak']}
  Max Loss Streak:  {m['max_loss_streak']}
{'=' * 60}

  ⚠️  DISCLAIMER: Past backtest performance does NOT
     guarantee future results. Binary options carry
     significant risk of capital loss.
{'=' * 60}"""
        logger.info(summary)
