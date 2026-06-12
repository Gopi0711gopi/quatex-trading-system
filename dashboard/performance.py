"""
QuaTeX Performance Dashboard — Visualization and report generation.

Creates equity curves, win rate charts, and comprehensive HTML reports
from backtest results and trade logs.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from config.settings import settings
from config.logging_config import get_logger

logger = get_logger("engine")

# Global style
sns.set_theme(style="darkgrid")
plt.rcParams.update({
    "figure.facecolor": "#1a1a2e",
    "axes.facecolor": "#16213e",
    "axes.edgecolor": "#e94560",
    "axes.labelcolor": "#eee",
    "text.color": "#eee",
    "xtick.color": "#aaa",
    "ytick.color": "#aaa",
    "grid.color": "#2a2a4a",
    "figure.figsize": (14, 6),
    "font.size": 11,
})

COLORS = {
    "profit": "#00e676",
    "loss": "#ff1744",
    "equity": "#448aff",
    "drawdown": "#ff6d00",
    "neutral": "#90a4ae",
    "accent": "#e94560",
}


def plot_equity_curve(
    equity: list,
    trades: Optional[list] = None,
    save_path: Optional[str] = None,
) -> None:
    """
    Plot equity curve with drawdown overlay.

    Args:
        equity: List of balance values over time.
        trades: Optional list of trade dicts for win/loss markers.
        save_path: File path to save the chart (default: outputs/equity_curve.png).
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[3, 1], sharex=True)

    equity_arr = np.array(equity)
    x = np.arange(len(equity_arr))

    # ── Equity Curve ──
    ax1.fill_between(x, equity_arr[0], equity_arr, alpha=0.15, color=COLORS["equity"])
    ax1.plot(x, equity_arr, color=COLORS["equity"], linewidth=2, label="Equity")

    # Mark trades
    if trades:
        for t in trades:
            idx = t.get("index", 0)
            if idx < len(equity):
                color = COLORS["profit"] if t["result"] == "WIN" else COLORS["loss"]
                ax1.scatter(idx, equity_arr[min(idx, len(equity_arr)-1)],
                          color=color, s=15, alpha=0.7, zorder=5)

    ax1.axhline(y=equity_arr[0], color=COLORS["neutral"], linestyle="--", alpha=0.5, label="Starting Balance")
    ax1.set_title("QuaTeX Equity Curve", fontsize=16, fontweight="bold", color=COLORS["accent"])
    ax1.set_ylabel("Balance ($)")
    ax1.legend(loc="upper left", facecolor="#1a1a2e", edgecolor="#444")

    # ── Drawdown ──
    peak = np.maximum.accumulate(equity_arr)
    drawdown = (peak - equity_arr) / peak * 100

    ax2.fill_between(x, 0, -drawdown, alpha=0.4, color=COLORS["drawdown"])
    ax2.plot(x, -drawdown, color=COLORS["drawdown"], linewidth=1)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Candle Index")
    ax2.set_title("Drawdown", fontsize=12, color=COLORS["neutral"])

    plt.tight_layout()
    _save_figure(fig, save_path or "outputs/equity_curve.png")


def plot_win_rate_breakdown(trades: list, save_path: Optional[str] = None) -> None:
    """Plot win rate by strategy and by direction."""
    if not trades:
        return

    df = pd.DataFrame(trades)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── By Direction ──
    ax = axes[0]
    for direction in ["CALL", "PUT"]:
        subset = df[df["direction"] == direction]
        if len(subset) > 0:
            wr = (subset["result"] == "WIN").mean() * 100
            count = len(subset)
            color = COLORS["profit"] if wr > 50 else COLORS["loss"]
            ax.bar(direction, wr, color=color, alpha=0.8, edgecolor="#fff", linewidth=0.5)
            ax.text(direction, wr + 1, f"{wr:.1f}%\n(n={count})",
                   ha="center", fontsize=10, color="#eee")

    ax.set_ylabel("Win Rate (%)")
    ax.set_title("Win Rate by Direction", fontsize=13, fontweight="bold")
    ax.axhline(y=50, color=COLORS["neutral"], linestyle="--", alpha=0.5)
    ax.set_ylim(0, 100)

    # ── P&L Distribution ──
    ax = axes[1]
    pnls = df["pnl"].values
    win_pnls = pnls[pnls > 0]
    loss_pnls = pnls[pnls < 0]

    if len(win_pnls) > 0:
        ax.hist(win_pnls, bins=20, alpha=0.7, color=COLORS["profit"], label="Wins", edgecolor="#fff", linewidth=0.3)
    if len(loss_pnls) > 0:
        ax.hist(loss_pnls, bins=20, alpha=0.7, color=COLORS["loss"], label="Losses", edgecolor="#fff", linewidth=0.3)

    ax.set_xlabel("P&L ($)")
    ax.set_ylabel("Frequency")
    ax.set_title("P&L Distribution", fontsize=13, fontweight="bold")
    ax.legend(facecolor="#1a1a2e", edgecolor="#444")

    plt.tight_layout()
    _save_figure(fig, save_path or "outputs/win_rate_breakdown.png")


def plot_confidence_vs_outcome(trades: list, save_path: Optional[str] = None) -> None:
    """Scatter plot: signal confidence vs actual outcome."""
    if not trades:
        return

    df = pd.DataFrame(trades)
    fig, ax = plt.subplots(figsize=(10, 6))

    wins = df[df["result"] == "WIN"]
    losses = df[df["result"] == "LOSS"]

    ax.scatter(wins["confidence"], wins["pnl"], c=COLORS["profit"], alpha=0.6, s=30, label="Win")
    ax.scatter(losses["confidence"], losses["pnl"], c=COLORS["loss"], alpha=0.6, s=30, label="Loss")

    ax.axhline(y=0, color=COLORS["neutral"], linestyle="--", alpha=0.5)
    ax.set_xlabel("Signal Confidence")
    ax.set_ylabel("P&L ($)")
    ax.set_title("Confidence vs Outcome", fontsize=14, fontweight="bold", color=COLORS["accent"])
    ax.legend(facecolor="#1a1a2e", edgecolor="#444")

    plt.tight_layout()
    _save_figure(fig, save_path or "outputs/confidence_vs_outcome.png")


def generate_html_report(result, output_path: Optional[str] = None) -> str:
    """Generate a complete HTML performance report."""
    m = result.metrics
    output_dir = Path(settings.project_root) / "outputs"
    output_dir.mkdir(exist_ok=True)

    # Generate charts
    plot_equity_curve(result.equity_curve, result.trades)
    plot_win_rate_breakdown(result.trades)
    plot_confidence_vs_outcome(result.trades)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>QuaTeX Backtest Report</title>
<style>
body {{ font-family: 'Segoe UI', sans-serif; background: #1a1a2e; color: #eee; padding: 40px; }}
h1 {{ color: #e94560; border-bottom: 2px solid #e94560; padding-bottom: 10px; }}
h2 {{ color: #448aff; }}
.metrics {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 20px 0; }}
.metric {{ background: #16213e; border-radius: 8px; padding: 20px; text-align: center; border: 1px solid #2a2a4a; }}
.metric .value {{ font-size: 28px; font-weight: bold; color: #e94560; }}
.metric .label {{ font-size: 12px; color: #90a4ae; margin-top: 4px; }}
.positive {{ color: #00e676 !important; }}
.negative {{ color: #ff1744 !important; }}
img {{ max-width: 100%; border-radius: 8px; margin: 10px 0; }}
.disclaimer {{ background: #2a1a1a; border-left: 4px solid #ff1744; padding: 16px; margin: 20px 0; border-radius: 0 8px 8px 0; }}
table {{ width: 100%; border-collapse: collapse; margin: 10px 0; }}
th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #2a2a4a; }}
th {{ background: #0f3460; color: #448aff; }}
</style>
</head>
<body>
<h1>📊 QuaTeX Backtest Report</h1>
<p><strong>Asset:</strong> {result.asset} | <strong>Timeframe:</strong> {result.timeframe}</p>
<p><strong>Period:</strong> {result.start_date} → {result.end_date}</p>

<div class="metrics">
<div class="metric"><div class="value">{m.get('total_trades', 0)}</div><div class="label">Total Trades</div></div>
<div class="metric"><div class="value {'positive' if m.get('win_rate',0) > 0.5 else 'negative'}">{m.get('win_rate',0)*100:.1f}%</div><div class="label">Win Rate</div></div>
<div class="metric"><div class="value {'positive' if m.get('total_pnl',0) > 0 else 'negative'}">${m.get('total_pnl',0):+.2f}</div><div class="label">Total P&L</div></div>
<div class="metric"><div class="value">{m.get('profit_factor',0):.2f}</div><div class="label">Profit Factor</div></div>
<div class="metric"><div class="value">{m.get('sharpe_ratio',0):.2f}</div><div class="label">Sharpe Ratio</div></div>
<div class="metric"><div class="value negative">{m.get('max_drawdown_pct',0):.1f}%</div><div class="label">Max Drawdown</div></div>
<div class="metric"><div class="value">${m.get('final_balance',0):.2f}</div><div class="label">Final Balance</div></div>
<div class="metric"><div class="value {'positive' if m.get('return_pct',0) > 0 else 'negative'}">{m.get('return_pct',0):+.1f}%</div><div class="label">Return</div></div>
</div>

<h2>Equity Curve</h2>
<img src="equity_curve.png" alt="Equity Curve">

<h2>Win Rate Analysis</h2>
<img src="win_rate_breakdown.png" alt="Win Rate Breakdown">

<h2>Confidence vs Outcome</h2>
<img src="confidence_vs_outcome.png" alt="Confidence vs Outcome">

<h2>Detailed Metrics</h2>
<table>
<tr><th>Metric</th><th>Value</th></tr>
<tr><td>Average Win</td><td>${m.get('avg_win',0):.2f}</td></tr>
<tr><td>Average Loss</td><td>${m.get('avg_loss',0):.2f}</td></tr>
<tr><td>Expectancy</td><td>${m.get('expectancy',0):.4f}</td></tr>
<tr><td>Max Win Streak</td><td>{m.get('max_win_streak',0)}</td></tr>
<tr><td>Max Loss Streak</td><td>{m.get('max_loss_streak',0)}</td></tr>
</table>

<div class="disclaimer">
<strong>⚠️ DISCLAIMER:</strong> This report is for educational and analytical purposes only.
Past backtest results do NOT guarantee future performance. Binary options trading carries
significant risk of capital loss. Never trade money you cannot afford to lose.
</div>
</body>
</html>"""

    report_path = output_dir / (output_path or "backtest_report.html")
    with open(report_path, "w") as f:
        f.write(html)

    logger.info("HTML report saved to %s", report_path)
    return str(report_path)


def _save_figure(fig, path: str) -> None:
    """Save matplotlib figure to outputs directory."""
    save_path = Path(settings.project_root) / path
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.debug("Chart saved: %s", save_path)
