#!/usr/bin/env python3
"""
QuaTeX Live Signal Monitor — Real-time signal generator for manual execution.

Runs continuously, fetching fresh market data every interval and generating
actionable CALL/PUT signals with confidence scores. You execute the trades
manually on Quotex.

Usage:
    python3 live_monitor.py --asset EURUSD=X --interval 60
    python3 live_monitor.py --asset BTC-USD --interval 30 --sound

Press Ctrl+C to stop.
"""

import argparse
import time
import os
import sys
from datetime import datetime

from config.logging_config import setup_logging, get_logger
from config.settings import settings
from core.data_ingestion import MarketDataProvider
from core.indicators import compute_all_indicators
from core.candle_patterns import detect_all_patterns
from ml.features import build_features
from ml.model import SignalModel
from engine.signal_engine import SignalEngine
from risk.risk_manager import RiskManager

logger = get_logger("live")


def clear_screen():
    os.system("clear" if os.name != "nt" else "cls")


def play_alert():
    """Play a terminal bell sound for signal alerts."""
    sys.stdout.write("\a")
    sys.stdout.flush()


def format_signal_display(result: dict, asset: str, scan_number: int) -> str:
    """Format a beautiful terminal display for the signal."""
    now = datetime.now().strftime("%H:%M:%S")
    
    lines = []
    lines.append("")
    lines.append("╔══════════════════════════════════════════════════════╗")
    lines.append("║        QuaTeX Live Signal Monitor                   ║")
    lines.append("╠══════════════════════════════════════════════════════╣")
    lines.append(f"║  Asset:    {asset:20s}  Scan #{scan_number:<8d}  ║")
    lines.append(f"║  Time:     {now:20s}                    ║")
    lines.append("╠══════════════════════════════════════════════════════╣")

    if result["action"] == "SKIP":
        lines.append("║                                                      ║")
        lines.append("║   ⏸️   NO SIGNAL — Waiting for setup...              ║")
        lines.append("║                                                      ║")
        reason = result.get("reason", "")[:48]
        lines.append(f"║   Reason: {reason:<43s}║")
        lines.append("║                                                      ║")
    else:
        action = result["action"]
        conf = result["confidence"]
        expiry = result["expiry_minutes"]
        stake = result["position_size"]

        if action == "CALL":
            emoji = "📈"
            color = "\033[92m"  # Green
        else:
            emoji = "📉"
            color = "\033[91m"  # Red

        reset = "\033[0m"
        bold = "\033[1m"

        lines.append("║                                                      ║")
        lines.append(f"║   {bold}{color}🚨 SIGNAL: {emoji} {action:4s}{reset}                                 ║")
        lines.append("║                                                      ║")
        lines.append(f"║   Confidence:  {conf:.0%}                                  ║")
        lines.append(f"║   Expiry:      {expiry} minute(s)                           ║")
        lines.append(f"║   Stake:       ${stake:.2f}                                ║")
        lines.append("║                                                      ║")
        lines.append(f"║   {bold}→ Execute this trade NOW on Quotex!{reset}               ║")
        lines.append("║                                                      ║")

    lines.append("╠══════════════════════════════════════════════════════╣")
    lines.append("║  Strategy Breakdown:                                ║")
    
    for s in result.get("signals", []):
        name = s["strategy"][:18]
        direction = s["direction"]
        conf = s["confidence"]
        
        if direction == "CALL":
            arrow = "▲"
        elif direction == "PUT":
            arrow = "▼"
        else:
            arrow = "—"
        
        lines.append(f"║    {name:18s}  {arrow} {direction:4s}  (conf={conf:.2f})         ║")

    lines.append("╠══════════════════════════════════════════════════════╣")
    lines.append("║  Press Ctrl+C to stop monitoring                    ║")
    lines.append("╚══════════════════════════════════════════════════════╝")
    
    return "\n".join(lines)


def run_monitor(asset: str, timeframe: str, interval: int, use_sound: bool):
    """Main monitoring loop."""
    setup_logging()

    print("\n🔄 Initializing QuaTeX Live Monitor...")
    
    # Initialize components
    provider = MarketDataProvider()
    risk_manager = RiskManager()

    # Try loading a pre-trained ML model
    ml_model = None
    try:
        ml_model = SignalModel()
        ml_model.load()
        print("  ✅ ML model loaded")
    except FileNotFoundError:
        print("  ⚠️  No ML model found — using strategy voting only")
        print("     Run: python3 main.py train --asset {asset} --days 60 --save")

    engine = SignalEngine(ml_model=ml_model, risk_manager=risk_manager)

    print(f"  📊 Monitoring: {asset} ({timeframe})")
    print(f"  ⏱️  Scan interval: {interval}s")
    print(f"  🔊 Sound alerts: {'ON' if use_sound else 'OFF'}")
    print("\n  Starting in 3 seconds...")
    time.sleep(3)

    scan_count = 0
    signal_count = 0

    try:
        while True:
            scan_count += 1

            try:
                # Fetch latest data
                data = provider.get_data(
                    asset=asset,
                    timeframe=timeframe,
                    lookback_days=3,
                )

                if not data.is_valid:
                    print(f"\n⚠️  Failed to fetch data (scan #{scan_count}), retrying...")
                    time.sleep(interval)
                    continue

                # Enrich with indicators, patterns, and ML features
                df = compute_all_indicators(data.df)
                df = detect_all_patterns(df)
                df = build_features(df)

                # Generate signal
                result = engine.evaluate(asset, df)

                # Display
                clear_screen()
                display = format_signal_display(result, asset, scan_count)
                print(display)

                # Alert on actionable signal
                if result["action"] != "SKIP":
                    signal_count += 1
                    if use_sound:
                        play_alert()
                        play_alert()
                        play_alert()

                    logger.info(
                        "SIGNAL #%d: %s %s conf=%.2f expiry=%dm stake=$%.2f",
                        signal_count, asset, result["action"],
                        result["confidence"], result["expiry_minutes"],
                        result["position_size"],
                    )

                # Show stats bar
                print(f"\n  📊 Scans: {scan_count} | Signals: {signal_count} | Next scan in {interval}s")

            except Exception as e:
                logger.error("Scan error: %s", str(e))
                print(f"\n❌ Error: {e}")

            time.sleep(interval)

    except KeyboardInterrupt:
        print("\n\n  🛑 Monitor stopped.")
        print(f"  Total scans: {scan_count}")
        print(f"  Total signals: {signal_count}")
        print(f"  Session time: {scan_count * interval // 60} minutes\n")


def main():
    parser = argparse.ArgumentParser(
        description="QuaTeX Live Signal Monitor — Real-time trading signals",
    )
    parser.add_argument("--asset", default="EURUSD=X", help="Asset to monitor (default: EURUSD=X)")
    parser.add_argument("--timeframe", default="5m", help="Candle interval (default: 5m)")
    parser.add_argument("--interval", type=int, default=60, help="Seconds between scans (default: 60)")
    parser.add_argument("--sound", action="store_true", help="Enable sound alerts on signals")

    args = parser.parse_args()
    run_monitor(args.asset, args.timeframe, args.interval, args.sound)


if __name__ == "__main__":
    main()
