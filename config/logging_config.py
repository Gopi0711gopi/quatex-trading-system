"""
QuaTeX Logging Configuration — Structured logging with rich console output.

Sets up separate loggers for trading, ML, risk, and backtesting subsystems.
All logs go to both console (with color) and rotating file.
"""

import logging
import sys
from pathlib import Path
from logging.handlers import RotatingFileHandler
from config.settings import settings


def setup_logging() -> None:
    """
    Configure the logging system for QuaTeX.
    
    Creates:
        - Console handler with colored output (via rich if available)
        - File handler with rotation (10MB max, 5 backups)
        - Separate loggers: quatex.trading, quatex.ml, quatex.risk, quatex.backtest
    """
    # Ensure log directory exists
    log_path = Path(settings.project_root) / settings.logging.log_file
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # Root logger for quatex namespace
    root_logger = logging.getLogger("quatex")
    root_logger.setLevel(getattr(logging, settings.logging.level.upper(), logging.INFO))

    # Prevent duplicate handlers on re-init
    if root_logger.handlers:
        return

    # ─── Formatters ───────────────────────────────────────────────────────
    detailed_fmt = logging.Formatter(
        fmt="%(asctime)s │ %(name)-20s │ %(levelname)-8s │ %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_fmt = logging.Formatter(
        fmt="%(asctime)s │ %(levelname)-8s │ %(message)s",
        datefmt="%H:%M:%S",
    )

    # ─── Console Handler ─────────────────────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(console_fmt)

    # ─── File Handler (rotating) ─────────────────────────────────────────
    file_handler = RotatingFileHandler(
        filename=str(log_path),
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(detailed_fmt)

    # ─── Attach handlers ─────────────────────────────────────────────────
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    # ─── Create sub-loggers ──────────────────────────────────────────────
    # These inherit from quatex root but can be configured independently
    for name in ("trading", "ml", "risk", "backtest", "data", "engine"):
        logging.getLogger(f"quatex.{name}")

    root_logger.info("QuaTeX logging initialized [level=%s]", settings.logging.level)


def get_logger(subsystem: str) -> logging.Logger:
    """
    Get a named logger for a QuaTeX subsystem.

    Args:
        subsystem: One of 'trading', 'ml', 'risk', 'backtest', 'data', 'engine'

    Returns:
        Configured logger instance.
    
    Usage:
        logger = get_logger("trading")
        logger.info("Signal generated: CALL on EURUSD")
    """
    return logging.getLogger(f"quatex.{subsystem}")
