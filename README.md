# QuaTeX — AI-Assisted Binary Options Trading System

> **⚠️ IMPORTANT DISCLAIMER:** This software is for **educational and analytical purposes only**. Binary options trading carries significant risk of capital loss. Past backtest performance does NOT guarantee future results. Never trade money you cannot afford to lose.

## Overview

QuaTeX is a modular Python trading system that provides market analysis, strategy signal generation, ML-powered predictions, and backtesting for short-term binary options trading. It is designed as a **signal generator** — you execute trades manually on your platform.

### Key Features

- 📊 **40+ Technical Indicators** — EMA, RSI, MACD, Bollinger Bands, ADX, ATR, Stochastic, and more
- 🕯️ **Candlestick Pattern Recognition** — Doji, Engulfing, Pin Bar, Morning/Evening Star
- 🎯 **3 Trading Strategies** — Trend Following, Mean Reversion, Breakout
- 🤖 **ML Signal Pipeline** — XGBoost/RandomForest with walk-forward validation
- 🗳️ **Multi-Strategy Voting** — Requires majority agreement + confidence threshold
- 🛡️ **Risk Management** — Daily loss limits, position sizing, consecutive loss protection
- 📈 **Backtesting Engine** — Historical simulation with equity curves and Sharpe ratio
- 📑 **HTML Performance Reports** — Dark-themed charts and comprehensive metrics

### Architecture

```
quatex-project/
├── config/          # Settings, environment vars, logging
├── core/            # Data ingestion, indicators, candle patterns
├── strategies/      # Trend following, mean reversion, breakout
├── ml/              # Feature engineering, model training, evaluation
├── risk/            # Position sizing, loss limits, session filters
├── engine/          # Signal aggregation, backtester, trade logger
├── dashboard/       # Charts, reports, visualizations
├── tests/           # Unit tests
├── main.py          # CLI entry point
└── requirements.txt
```

## Quick Start

### 1. Install Dependencies

```bash
cd "quatex project"
python -m venv venv
source venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your preferred settings
```

### 3. Run a Backtest

```bash
python main.py backtest --asset EURUSD=X --timeframe 5m --days 30
```

### 4. Analyze Current Market

```bash
python main.py analyze --asset EURUSD=X
```

### 5. Train ML Model

```bash
python main.py train --asset EURUSD=X --days 60 --save
```

### 6. Generate Live Signal

```bash
python main.py signal --asset EURUSD=X
```

## Strategies

### 1. Momentum Rider (Trend Following)
- **Entry:** EMA(8) crosses EMA(21), MACD histogram confirms, ADX > 25
- **Best for:** London-NY overlap, trending pairs
- **Avoid:** ADX < 20, RSI extremes

### 2. Rubber Band (Mean Reversion)
- **Entry:** Price touches Bollinger Band extreme, RSI confirms oversold/overbought
- **Best for:** Range-bound markets, low volatility
- **Avoid:** Strong trends (ADX > 30)

### 3. Volatility Surge (Breakout)
- **Entry:** Price breaks support/resistance with volume spike
- **Best for:** After consolidation, session opens
- **Avoid:** False breakouts (no volume)

## Signal Voting System

All three strategies + ML model vote on each signal. Requirements:
- ≥2 strategies must agree on direction (CALL/PUT)
- Weighted confidence must exceed **65%**
- Risk manager must approve (session, loss limits, cooldown)

## Risk Management Rules

| Rule | Default | Purpose |
|------|---------|---------|
| Risk per trade | 2% of balance | Position sizing |
| Daily loss limit | 5% of balance | Stop trading for the day |
| Consecutive losses | 3 max | 15-minute cooldown |
| Trade cooldown | 60 seconds | Prevent overtrading |
| Session filter | 13:00-17:00 UTC | Trade during best hours |
| Volatility gate | ATR z-score > 2 | Skip erratic markets |

## ML Pipeline

- **Models:** XGBoost (primary), RandomForest (alternative)
- **Features:** 60+ features from indicators, price action, temporal patterns
- **Validation:** Walk-forward (no look-ahead bias)
- **Realistic accuracy:** Expect 52-60% (not 90%+ fantasy numbers)
- **Confidence threshold:** Only signals when P(class) > 60%

## Supported Assets

Forex: EUR/USD, GBP/USD, USD/JPY, AUD/USD, USD/CAD, NZD/USD, USD/CHF, EUR/GBP
Crypto: BTC/USD, ETH/USD
Commodities: Gold (GC=F)

## Honest Limitations

1. **No Quotex API** — This is a signal generator, not an auto-trader
2. **OTC markets** — Quotex OTC prices are internally generated and unavailable externally
3. **Binary options edge** — Even a 55% win rate is difficult to achieve consistently
4. **Market regimes change** — A strategy that works today may fail tomorrow
5. **Backtest ≠ Live** — Execution slippage, connection issues, and psychology affect live trading

## License

MIT — Use at your own risk.
