"""
QuaTeX ML Evaluation — Walk-forward validation and performance metrics.

Uses time-series-aware splitting to prevent data leakage.
Reports accuracy, precision, recall, F1, AUC-ROC, and calibration.
"""

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss, confusion_matrix,
)

from ml.model import SignalModel
from ml.features import get_feature_columns
from config.settings import settings
from config.logging_config import get_logger

logger = get_logger("ml")
MC = settings.ml


def walk_forward_validation(
    df: pd.DataFrame,
    model_type: str = "xgboost",
    train_window: int = 500,
    test_window: int = 100,
    step_size: int = 50,
) -> dict:
    """
    Walk-forward cross-validation for time-series data.

    Trains on a rolling window, tests on the next segment, then rolls forward.
    This prevents look-ahead bias that standard k-fold would introduce.

    Args:
        df: DataFrame with features and 'label' column.
        model_type: 'xgboost' or 'random_forest'.
        train_window: Number of rows for training.
        test_window: Number of rows for testing.
        step_size: How many rows to advance each fold.

    Returns:
        Dict with aggregated metrics and per-fold results.
    """
    feature_cols = get_feature_columns(df)
    mask = df["label"].notna()
    df_clean = df[mask].reset_index(drop=True)

    if len(df_clean) < train_window + test_window:
        logger.warning("Insufficient data for walk-forward: %d rows", len(df_clean))
        return {"error": "Insufficient data", "rows": len(df_clean)}

    all_preds = []
    all_probs = []
    all_labels = []
    fold_results = []

    fold = 0
    start = 0

    while start + train_window + test_window <= len(df_clean):
        train_end = start + train_window
        test_end = train_end + test_window

        train_df = df_clean.iloc[start:train_end]
        test_df = df_clean.iloc[train_end:test_end]

        # Train model on this window
        model = SignalModel(model_type=model_type)
        model.train(train_df)

        if not model.is_trained:
            start += step_size
            continue

        # Predict on test window
        X_test = test_df[feature_cols].values
        y_test = test_df["label"].values.astype(int)

        probas = model.model.predict_proba(X_test)[:, 1]
        preds = (probas > 0.5).astype(int)

        # Store results
        all_preds.extend(preds)
        all_probs.extend(probas)
        all_labels.extend(y_test)

        fold_acc = accuracy_score(y_test, preds)
        fold_results.append({
            "fold": fold,
            "train_start": start,
            "train_end": train_end,
            "test_start": train_end,
            "test_end": test_end,
            "accuracy": fold_acc,
            "samples": len(y_test),
        })

        logger.debug("Fold %d: acc=%.3f (%d samples)", fold, fold_acc, len(y_test))

        fold += 1
        start += step_size

    if len(all_labels) == 0:
        return {"error": "No valid folds completed"}

    # Aggregate metrics
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    metrics = compute_metrics(all_labels, all_preds, all_probs)
    metrics["n_folds"] = len(fold_results)
    metrics["total_test_samples"] = len(all_labels)
    metrics["fold_results"] = fold_results

    # Overfitting detection
    fold_accs = [f["accuracy"] for f in fold_results]
    metrics["accuracy_std"] = np.std(fold_accs)
    metrics["accuracy_trend"] = np.polyfit(range(len(fold_accs)), fold_accs, 1)[0]

    logger.info(
        "Walk-forward complete: %d folds, acc=%.3f, AUC=%.3f",
        metrics["n_folds"], metrics["accuracy"], metrics.get("auc_roc", 0),
    )

    return metrics


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    """Compute comprehensive classification metrics."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

    try:
        metrics["auc_roc"] = roc_auc_score(y_true, y_prob)
    except ValueError:
        metrics["auc_roc"] = 0.5

    try:
        metrics["log_loss"] = log_loss(y_true, y_prob)
    except ValueError:
        metrics["log_loss"] = float("inf")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()

    # Additional trading-specific metrics
    # Only count trades where model was confident
    confident_mask = (y_prob > MC.confidence_threshold) | (y_prob < (1 - MC.confidence_threshold))
    if confident_mask.sum() > 0:
        conf_preds = y_pred[confident_mask]
        conf_labels = y_true[confident_mask]
        metrics["confident_accuracy"] = accuracy_score(conf_labels, conf_preds)
        metrics["confident_trades_pct"] = confident_mask.mean() * 100
    else:
        metrics["confident_accuracy"] = 0
        metrics["confident_trades_pct"] = 0

    return metrics


def print_evaluation_report(metrics: dict) -> str:
    """Format metrics as a human-readable report string."""
    if "error" in metrics:
        return f"Evaluation Error: {metrics['error']}"

    lines = [
        "=" * 60,
        "  QuaTeX ML Evaluation Report",
        "=" * 60,
        f"  Folds:              {metrics.get('n_folds', 'N/A')}",
        f"  Test Samples:       {metrics.get('total_test_samples', 'N/A')}",
        "-" * 60,
        f"  Accuracy:           {metrics['accuracy']:.4f}",
        f"  Precision:          {metrics['precision']:.4f}",
        f"  Recall:             {metrics['recall']:.4f}",
        f"  F1 Score:           {metrics['f1']:.4f}",
        f"  AUC-ROC:            {metrics.get('auc_roc', 'N/A'):.4f}" if isinstance(metrics.get('auc_roc'), float) else "",
        f"  Log Loss:           {metrics.get('log_loss', 'N/A'):.4f}" if isinstance(metrics.get('log_loss'), float) else "",
        "-" * 60,
        f"  Confident Accuracy: {metrics.get('confident_accuracy', 0):.4f}",
        f"  Confident Trades:   {metrics.get('confident_trades_pct', 0):.1f}%",
        "-" * 60,
        f"  Accuracy Std:       {metrics.get('accuracy_std', 0):.4f}",
        f"  Accuracy Trend:     {metrics.get('accuracy_trend', 0):.6f}",
        "=" * 60,
    ]

    report = "\n".join(l for l in lines if l)
    logger.info("\n%s", report)
    return report
