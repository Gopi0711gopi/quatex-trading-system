"""
QuaTeX Settings — Central configuration for the trading system.

Loads settings from environment variables with sensible defaults.
All trading parameters, risk limits, and ML configs live here.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List
from dotenv import load_dotenv

# ─── Load .env file ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env(key: str, default: str = "") -> str:
    """Get environment variable with default."""
    return os.getenv(key, default)


def _env_float(key: str, default: float = 0.0) -> float:
    return float(_env(key, str(default)))


def _env_int(key: str, default: int = 0) -> int:
    return int(_env(key, str(default)))


# ─── Data Classes ─────────────────────────────────────────────────────────────

@dataclass
class AccountConfig:
    """Trading account parameters."""
    balance: float = _env_float("ACCOUNT_BALANCE", 1000.0)
    risk_per_trade_pct: float = _env_float("RISK_PER_TRADE_PCT", 2.0)
    max_daily_loss_pct: float = _env_float("MAX_DAILY_LOSS_PCT", 5.0)
    payout_rate: float = _env_float("PAYOUT_RATE", 0.85)

    @property
    def risk_per_trade(self) -> float:
        """Dollar amount risked per trade."""
        return self.balance * (self.risk_per_trade_pct / 100)

    @property
    def max_daily_loss(self) -> float:
        """Maximum dollar loss before stopping for the day."""
        return self.balance * (self.max_daily_loss_pct / 100)


@dataclass
class TradingConfig:
    """Market and trading parameters."""
    default_asset: str = _env("DEFAULT_ASSET", "EURUSD=X")
    default_timeframe: str = _env("DEFAULT_TIMEFRAME", "5m")
    default_expiry_minutes: int = _env_int("DEFAULT_EXPIRY_MINUTES", 3)

    # Session filter — UTC hours for London-NY overlap
    session_start_hour: int = _env_int("SESSION_START_HOUR", 13)
    session_end_hour: int = _env_int("SESSION_END_HOUR", 17)

    # Risk controls
    max_consecutive_losses: int = _env_int("MAX_CONSECUTIVE_LOSSES", 3)
    cooldown_seconds: int = _env_int("COOLDOWN_SECONDS", 60)
    max_open_trades: int = _env_int("MAX_OPEN_TRADES", 2)

    # Supported assets for analysis
    # yfinance tickers for forex pairs available on Quotex
    assets: List[str] = field(default_factory=lambda: [
        "EURUSD=X",   # EUR/USD
        "GBPUSD=X",   # GBP/USD
        "USDJPY=X",   # USD/JPY
        "AUDUSD=X",   # AUD/USD
        "USDCAD=X",   # USD/CAD
        "NZDUSD=X",   # NZD/USD
        "USDCHF=X",   # USD/CHF
        "EURGBP=X",   # EUR/GBP
        "BTC-USD",    # Bitcoin
        "ETH-USD",    # Ethereum
        "GC=F",       # Gold futures
    ])


@dataclass
class MLConfig:
    """Machine learning pipeline parameters."""
    confidence_threshold: float = _env_float("ML_CONFIDENCE_THRESHOLD", 0.60)
    training_window: int = _env_int("ML_TRAINING_WINDOW", 500)
    retrain_interval: int = _env_int("ML_RETRAIN_INTERVAL", 100)

    # XGBoost defaults tuned for financial data (conservative to prevent overfitting)
    xgb_max_depth: int = 4
    xgb_learning_rate: float = 0.05
    xgb_n_estimators: int = 200
    xgb_reg_lambda: float = 1.0
    xgb_reg_alpha: float = 0.5
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.8

    # Random Forest defaults
    rf_n_estimators: int = 150
    rf_max_depth: int = 6
    rf_min_samples_leaf: int = 20

    # Feature engineering
    feature_windows: List[int] = field(default_factory=lambda: [5, 10, 20, 50])
    lag_periods: List[int] = field(default_factory=lambda: [1, 2, 3, 5])


@dataclass
class IndicatorConfig:
    """Technical indicator parameters."""
    # EMAs
    ema_fast: int = 8
    ema_mid: int = 21
    ema_slow: int = 50

    # RSI
    rsi_period: int = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0

    # MACD
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9

    # Bollinger Bands
    bb_period: int = 20
    bb_std: float = 2.0

    # ATR
    atr_period: int = 14

    # Stochastic
    stoch_k: int = 14
    stoch_d: int = 3
    stoch_smooth: int = 3

    # ADX
    adx_period: int = 14
    adx_trend_threshold: float = 25.0

    # Volume
    volume_sma_period: int = 20


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str = _env("LOG_LEVEL", "INFO")
    log_file: str = _env("LOG_FILE", "logs/quatex.log")
    trade_log_file: str = "logs/trades.csv"


# ─── Singleton Settings ───────────────────────────────────────────────────────

class Settings:
    """
    Central settings object — single source of truth for all configuration.

    Usage:
        from config.settings import settings
        print(settings.account.balance)
        print(settings.trading.default_asset)
    """

    def __init__(self):
        self.account = AccountConfig()
        self.trading = TradingConfig()
        self.ml = MLConfig()
        self.indicators = IndicatorConfig()
        self.logging = LoggingConfig()
        self.project_root = PROJECT_ROOT

    def __repr__(self) -> str:
        return (
            f"QuaTeX Settings(\n"
            f"  account_balance=${self.account.balance:,.2f}\n"
            f"  risk_per_trade={self.account.risk_per_trade_pct}%\n"
            f"  max_daily_loss={self.account.max_daily_loss_pct}%\n"
            f"  payout_rate={self.account.payout_rate*100:.0f}%\n"
            f"  default_asset={self.trading.default_asset}\n"
            f"  timeframe={self.trading.default_timeframe}\n"
            f"  session={self.trading.session_start_hour}:00-{self.trading.session_end_hour}:00 UTC\n"
            f"  ml_confidence_threshold={self.ml.confidence_threshold}\n"
            f")"
        )


# Module-level singleton
settings = Settings()
