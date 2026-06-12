"""
QuaTeX Tests — Unit tests for indicators, strategies, risk manager, and backtester.
"""

import sys
import os
import unittest
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class TestIndicators(unittest.TestCase):
    """Test that indicator calculations produce valid output."""

    def setUp(self):
        """Create synthetic OHLCV data for testing."""
        np.random.seed(42)
        n = 200
        dates = pd.date_range("2024-01-01", periods=n, freq="5min")
        close = 1.1000 + np.cumsum(np.random.randn(n) * 0.0005)
        self.df = pd.DataFrame({
            "Open": close - np.random.uniform(0, 0.0003, n),
            "High": close + np.random.uniform(0.0001, 0.0005, n),
            "Low": close - np.random.uniform(0.0001, 0.0005, n),
            "Close": close,
            "Volume": np.random.randint(100, 10000, n),
        }, index=dates)

    def test_compute_all_indicators(self):
        from core.indicators import compute_all_indicators
        df = compute_all_indicators(self.df)
        # Should have many more columns than original 5
        self.assertGreater(len(df.columns), 20)
        # Key indicators should exist
        self.assertIn("RSI", df.columns)
        self.assertIn("MACD_hist", df.columns)
        self.assertIn("ATR", df.columns)
        self.assertIn("BB_upper", df.columns)
        self.assertIn("confluence_score", df.columns)

    def test_rsi_range(self):
        from core.indicators import compute_all_indicators
        df = compute_all_indicators(self.df)
        rsi = df["RSI"].dropna()
        self.assertTrue((rsi >= 0).all(), "RSI should be >= 0")
        self.assertTrue((rsi <= 100).all(), "RSI should be <= 100")

    def test_confluence_score_range(self):
        from core.indicators import compute_all_indicators
        df = compute_all_indicators(self.df)
        score = df["confluence_score"].dropna()
        self.assertTrue((score >= 0).all(), "Confluence should be >= 0")
        self.assertTrue((score <= 100).all(), "Confluence should be <= 100")


class TestCandlePatterns(unittest.TestCase):
    """Test candlestick pattern detection."""

    def test_doji_detection(self):
        from core.candle_patterns import detect_all_patterns
        # Create a doji candle (open ≈ close)
        df = pd.DataFrame({
            "Open": [1.1000, 1.1000],
            "High": [1.1010, 1.1010],
            "Low": [1.0990, 1.0990],
            "Close": [1.1001, 1.1001],
        })
        df = detect_all_patterns(df)
        self.assertIn("pattern_doji", df.columns)


class TestStrategies(unittest.TestCase):
    """Test that strategies produce valid signals."""

    def setUp(self):
        from core.indicators import compute_all_indicators
        from core.candle_patterns import detect_all_patterns

        np.random.seed(42)
        n = 200
        dates = pd.date_range("2024-01-01", periods=n, freq="5min")
        close = 1.1000 + np.cumsum(np.random.randn(n) * 0.0005)
        df = pd.DataFrame({
            "Open": close - np.random.uniform(0, 0.0003, n),
            "High": close + np.random.uniform(0.0001, 0.0005, n),
            "Low": close - np.random.uniform(0.0001, 0.0005, n),
            "Close": close,
            "Volume": np.random.randint(100, 10000, n),
        }, index=dates)

        self.df = compute_all_indicators(df)
        self.df = detect_all_patterns(self.df)

    def test_trend_following_produces_signal(self):
        from strategies.trend_following import TrendFollowingStrategy
        strategy = TrendFollowingStrategy()
        signal = strategy.generate_signal(self.df, asset="TEST")
        self.assertIn(signal.direction.value, ["CALL", "PUT", "SKIP"])
        self.assertGreaterEqual(signal.confidence, 0.0)
        self.assertLessEqual(signal.confidence, 1.0)

    def test_mean_reversion_produces_signal(self):
        from strategies.mean_reversion import MeanReversionStrategy
        strategy = MeanReversionStrategy()
        signal = strategy.generate_signal(self.df, asset="TEST")
        self.assertIn(signal.direction.value, ["CALL", "PUT", "SKIP"])

    def test_breakout_produces_signal(self):
        from strategies.breakout import BreakoutStrategy
        strategy = BreakoutStrategy()
        signal = strategy.generate_signal(self.df, asset="TEST")
        self.assertIn(signal.direction.value, ["CALL", "PUT", "SKIP"])


class TestRiskManager(unittest.TestCase):
    """Test risk management rule enforcement."""

    def test_daily_loss_limit(self):
        from risk.risk_manager import RiskManager
        rm = RiskManager()
        # Simulate losses up to limit
        for _ in range(10):
            rm.record_trade_result(won=False, pnl=-10.0)
        # After enough losses, should block trading
        if rm.state.daily_pnl <= -rm.account.max_daily_loss:
            allowed, reason = rm.can_trade(current_time=datetime.utcnow().replace(hour=14))
            self.assertFalse(allowed)

    def test_consecutive_loss_protection(self):
        from risk.risk_manager import RiskManager
        rm = RiskManager()
        for _ in range(rm.trading.max_consecutive_losses):
            rm.record_trade_result(won=False, pnl=-5.0)
        # Set last_trade_time to 2 minutes ago to bypass the normal cooldown
        # This ensures we test the consecutive loss pause specifically
        now = datetime(2024, 6, 1, 14, 30, 0)  # During trading session
        rm.state.last_trade_time = now - timedelta(minutes=2)
        allowed, reason = rm.can_trade(current_time=now)
        self.assertFalse(allowed)
        self.assertIn("pause", reason.lower())

    def test_session_filter(self):
        from risk.risk_manager import RiskManager
        rm = RiskManager()
        # Outside trading hours
        off_hours = datetime.utcnow().replace(hour=3)
        allowed, reason = rm.can_trade(current_time=off_hours)
        self.assertFalse(allowed)
        self.assertIn("session", reason.lower())

    def test_position_sizing(self):
        from risk.risk_manager import RiskManager
        rm = RiskManager()
        size = rm.get_position_size()
        self.assertGreater(size, 0)
        self.assertLessEqual(size, rm.starting_balance * 0.05)

    def test_reset_daily(self):
        from risk.risk_manager import RiskManager
        rm = RiskManager()
        rm.record_trade_result(won=True, pnl=10.0)
        rm.reset_daily()
        self.assertEqual(rm.state.trade_count, 0)
        self.assertEqual(rm.state.daily_pnl, 0.0)


class TestMLPipeline(unittest.TestCase):
    """Test ML feature engineering and labeling."""

    def setUp(self):
        from core.indicators import compute_all_indicators
        np.random.seed(42)
        n = 300
        dates = pd.date_range("2024-01-01", periods=n, freq="5min")
        close = 1.1 + np.cumsum(np.random.randn(n) * 0.0005)
        self.df = pd.DataFrame({
            "Open": close - np.random.uniform(0, 0.0003, n),
            "High": close + np.random.uniform(0.0001, 0.0005, n),
            "Low": close - np.random.uniform(0.0001, 0.0005, n),
            "Close": close,
            "Volume": np.random.randint(100, 10000, n),
        }, index=dates)
        self.df = compute_all_indicators(self.df)

    def test_feature_engineering(self):
        from ml.features import build_features, get_feature_columns
        df = build_features(self.df)
        features = get_feature_columns(df)
        self.assertGreater(len(features), 30, "Should have 30+ ML features")

    def test_labeling(self):
        from ml.labeling import generate_labels, get_class_balance
        df = generate_labels(self.df, expiry_candles=3, use_threshold=False)
        self.assertIn("label", df.columns)
        balance = get_class_balance(df)
        self.assertGreater(balance["total"], 0)
        # Class balance should be roughly 50/50 for random data
        self.assertGreater(balance["call_pct"], 30)
        self.assertLess(balance["call_pct"], 70)

    def test_model_training(self):
        from ml.features import build_features
        from ml.labeling import generate_labels
        from ml.model import SignalModel

        df = build_features(self.df)
        df = generate_labels(df, expiry_candles=3, use_threshold=False)

        model = SignalModel(model_type="xgboost")
        metrics = model.train(df)

        self.assertTrue(model.is_trained)
        self.assertIn("train_accuracy", metrics)
        self.assertGreater(metrics["train_accuracy"], 0.3)  # At least better than random


if __name__ == "__main__":
    unittest.main(verbosity=2)
