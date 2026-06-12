#!/usr/bin/env python3
"""
QuaTeX — AI-Assisted Binary Options Trading System

CLI entry point for backtesting, analysis, ML training, and signal generation.

Usage:
    python main.py backtest --asset EURUSD=X --timeframe 5m --days 30
    python main.py analyze --asset EURUSD=X
    python main.py train --asset EURUSD=X --days 60
    python main.py signal --asset EURUSD=X
    python main.py report
"""

import argparse
import sys
import json
from datetime import datetime

from config.logging_config import setup_logging, get_logger
from config.settings import settings


def cmd_backtest(args):
    """Run a historical backtest."""
    from engine.backtester import Backtester
    from dashboard.performance import generate_html_report

    logger = get_logger("backtest")
    logger.info("Starting backtest: %s %s (%d days)", args.asset, args.timeframe, args.days)

    bt = Backtester(use_ml=not args.no_ml)
    result = bt.run(
        asset=args.asset,
        timeframe=args.timeframe,
        lookback_days=args.days,
    )

    if result.trades:
        report_path = generate_html_report(result)
        logger.info("Report generated: %s", report_path)
        print(f"\n✅ Backtest complete! Report: {report_path}")
    else:
        print("\n⚠️  No trades were generated during the backtest period.")

    return result


def cmd_analyze(args):
    """Analyze current market conditions for an asset."""
    from core.data_ingestion import MarketDataProvider
    from core.indicators import compute_all_indicators
    from core.candle_patterns import detect_all_patterns

    logger = get_logger("data")
    provider = MarketDataProvider()

    print(f"\n📊 Analyzing {args.asset} ({args.timeframe})...")
    data = provider.get_data(asset=args.asset, timeframe=args.timeframe, lookback_days=args.days)

    if not data.is_valid:
        print("❌ Failed to fetch valid data.")
        return

    df = compute_all_indicators(data.df)
    df = detect_all_patterns(df)
    latest = df.iloc[-1]

    print(f"\n{'=' * 50}")
    print(f"  Market Analysis: {args.asset}")
    print(f"{'=' * 50}")
    print(f"  Latest Price:     {latest['Close']:.5f}")
    print(f"  RSI:              {latest.get('RSI', 'N/A'):.1f}" if not isinstance(latest.get('RSI'), str) else "")
    print(f"  MACD Histogram:   {latest.get('MACD_hist', 'N/A'):.6f}" if not isinstance(latest.get('MACD_hist'), str) else "")
    print(f"  ADX:              {latest.get('ADX', 'N/A'):.1f}" if not isinstance(latest.get('ADX'), str) else "")
    print(f"  ATR:              {latest.get('ATR', 'N/A'):.6f}" if not isinstance(latest.get('ATR'), str) else "")
    print(f"  BB %B:            {latest.get('BB_pctB', 'N/A'):.3f}" if not isinstance(latest.get('BB_pctB'), str) else "")
    print(f"  Confluence Score: {latest.get('confluence_score', 'N/A'):.1f}" if not isinstance(latest.get('confluence_score'), str) else "")
    print(f"  Pattern Score:    {latest.get('pattern_score', 0)}")
    print(f"  High Volatility:  {'⚠️  YES' if latest.get('high_volatility', 0) else '✅ No'}")
    print(f"  Strong Trend:     {'📈 YES' if latest.get('strong_trend', 0) else '➡️  No'}")
    print(f"{'=' * 50}")


def cmd_train(args):
    """Train the ML model on historical data."""
    from core.data_ingestion import MarketDataProvider
    from core.indicators import compute_all_indicators
    from ml.features import build_features
    from ml.labeling import generate_labels
    from ml.model import SignalModel
    from ml.evaluation import walk_forward_validation, print_evaluation_report

    logger = get_logger("ml")
    print(f"\n🤖 Training ML model on {args.asset} ({args.days} days)...")

    provider = MarketDataProvider()
    data = provider.get_data(asset=args.asset, timeframe=args.timeframe, lookback_days=args.days)

    if not data.is_valid:
        print("❌ Failed to fetch valid data.")
        return

    df = compute_all_indicators(data.df)
    df = build_features(df)
    df = generate_labels(df, expiry_candles=3)

    print(f"  Data: {len(df)} rows, {len(df.columns)} features")

    # Walk-forward validation
    print("\n📊 Running walk-forward validation...")
    metrics = walk_forward_validation(df, model_type=args.model)
    report = print_evaluation_report(metrics)
    print(report)

    # Train final model and save
    if args.save:
        model = SignalModel(model_type=args.model)
        model.train(df)
        model.save()
        print(f"\n💾 Model saved to models/signal_model.pkl")

        # Show feature importance
        fi = model.get_feature_importance(top_n=10)
        if not fi.empty:
            print("\n🔑 Top 10 Features:")
            for _, row in fi.iterrows():
                bar = "█" * int(row["importance"] * 100)
                print(f"  {row['feature']:30s} {bar} {row['importance']:.4f}")


def cmd_signal(args):
    """Generate a live signal for the current market state."""
    from core.data_ingestion import MarketDataProvider
    from core.indicators import compute_all_indicators
    from core.candle_patterns import detect_all_patterns
    from engine.signal_engine import SignalEngine
    from ml.model import SignalModel

    logger = get_logger("trading")
    print(f"\n🔍 Generating signal for {args.asset} ({args.timeframe})...")

    provider = MarketDataProvider()
    data = provider.get_data(asset=args.asset, timeframe=args.timeframe, lookback_days=7)

    if not data.is_valid:
        print("❌ Failed to fetch valid data.")
        return

    df = compute_all_indicators(data.df)
    df = detect_all_patterns(df)

    # Try to load ML model
    ml_model = None
    try:
        ml_model = SignalModel()
        ml_model.load()
        print("  ✅ ML model loaded")
    except FileNotFoundError:
        print("  ⚠️  No ML model found (run 'train' first)")
        ml_model = None

    engine = SignalEngine(ml_model=ml_model)
    result = engine.evaluate(args.asset, df)

    print(f"\n{'=' * 50}")
    print(f"  Signal Result")
    print(f"{'=' * 50}")

    if result["action"] == "SKIP":
        print(f"  Action:     ⏸️  SKIP")
        print(f"  Reason:     {result['reason']}")
    else:
        emoji = "📈" if result["action"] == "CALL" else "📉"
        print(f"  Action:     {emoji} {result['action']}")
        print(f"  Confidence: {result['confidence']:.2f}")
        print(f"  Expiry:     {result['expiry_minutes']} minutes")
        print(f"  Stake:      ${result['position_size']:.2f}")

    print(f"\n  Signals from strategies:")
    for s in result["signals"]:
        print(f"    {s['strategy']:20s} → {s['direction']} (conf={s['confidence']:.2f})")

    if result.get("reasons"):
        print(f"\n  Reasons:")
        for r in result["reasons"][:10]:
            print(f"    • {r}")

    print(f"{'=' * 50}")
    print(f"\n  ⚠️  Execute this signal MANUALLY on Quotex.")
    print(f"  This is NOT automated trading.")


def cmd_report(args):
    """View the latest trade log statistics."""
    from engine.trade_logger import TradeLogger

    trade_logger = TradeLogger()
    stats = trade_logger.get_statistics()

    print(f"\n{'=' * 50}")
    print(f"  Trade Log Statistics")
    print(f"{'=' * 50}")
    for k, v in stats.items():
        print(f"  {k:25s}: {v}")
    print(f"{'=' * 50}")


def main():
    parser = argparse.ArgumentParser(
        prog="quatex",
        description="QuaTeX — AI-Assisted Binary Options Trading System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py backtest --asset EURUSD=X --days 30
  python main.py analyze --asset BTC-USD --timeframe 1h
  python main.py train --asset EURUSD=X --days 60 --save
  python main.py signal --asset EURUSD=X

⚠️  DISCLAIMER: This tool is for educational purposes. Binary options
   trading carries significant risk. Never trade money you cannot
   afford to lose. Past performance does not guarantee future results.
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ── Backtest ──
    bt = subparsers.add_parser("backtest", help="Run historical backtest")
    bt.add_argument("--asset", default="EURUSD=X", help="Asset ticker (default: EURUSD=X)")
    bt.add_argument("--timeframe", default="5m", help="Candle interval (default: 5m)")
    bt.add_argument("--days", type=int, default=30, help="Days of history (default: 30)")
    bt.add_argument("--no-ml", action="store_true", help="Disable ML model")

    # ── Analyze ──
    an = subparsers.add_parser("analyze", help="Analyze current market conditions")
    an.add_argument("--asset", default="EURUSD=X", help="Asset ticker")
    an.add_argument("--timeframe", default="5m", help="Candle interval")
    an.add_argument("--days", type=int, default=7, help="Days of history")

    # ── Train ──
    tr = subparsers.add_parser("train", help="Train ML model")
    tr.add_argument("--asset", default="EURUSD=X", help="Asset ticker")
    tr.add_argument("--timeframe", default="5m", help="Candle interval")
    tr.add_argument("--days", type=int, default=60, help="Days of training data")
    tr.add_argument("--model", default="xgboost", choices=["xgboost", "random_forest"])
    tr.add_argument("--save", action="store_true", help="Save trained model")

    # ── Signal ──
    sg = subparsers.add_parser("signal", help="Generate live signal")
    sg.add_argument("--asset", default="EURUSD=X", help="Asset ticker")
    sg.add_argument("--timeframe", default="5m", help="Candle interval")

    # ── Report ──
    subparsers.add_parser("report", help="View trade log statistics")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    # Initialize logging
    setup_logging()

    # Dispatch to command handler
    commands = {
        "backtest": cmd_backtest,
        "analyze": cmd_analyze,
        "train": cmd_train,
        "signal": cmd_signal,
        "report": cmd_report,
    }

    handler = commands.get(args.command)
    if handler:
        handler(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
