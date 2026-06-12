"""
QuaTeX ML Models — XGBoost and RandomForest classifiers for signal prediction.

Walk-forward training with probability output and feature importance analysis.
Conservative hyperparameters to prevent overfitting on financial data.
"""

import os
from typing import Tuple, Optional
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from config.settings import settings
from config.logging_config import get_logger
from ml.features import get_feature_columns

logger = get_logger("ml")
MC = settings.ml


class SignalModel:
    """
    Base ML model wrapper for binary classification (CALL vs PUT).
    Provides training, prediction, feature importance, and persistence.
    """

    def __init__(self, model_type: str = "xgboost"):
        self.model_type = model_type
        self.model = self._create_model()
        self.feature_columns: list = []
        self.is_trained: bool = False
        self.training_accuracy: float = 0.0

    def _create_model(self):
        if self.model_type == "xgboost":
            return XGBClassifier(
                max_depth=MC.xgb_max_depth,
                learning_rate=MC.xgb_learning_rate,
                n_estimators=MC.xgb_n_estimators,
                reg_lambda=MC.xgb_reg_lambda,
                reg_alpha=MC.xgb_reg_alpha,
                subsample=MC.xgb_subsample,
                colsample_bytree=MC.xgb_colsample_bytree,
                objective="binary:logistic",
                eval_metric="logloss",
                use_label_encoder=False,
                random_state=42,
                verbosity=0,
            )
        elif self.model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=MC.rf_n_estimators,
                max_depth=MC.rf_max_depth,
                min_samples_leaf=MC.rf_min_samples_leaf,
                random_state=42,
                n_jobs=-1,
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def train(self, df: pd.DataFrame) -> dict:
        """
        Train the model on the given DataFrame.

        Args:
            df: DataFrame with features and 'label' column.

        Returns:
            Dict with training metrics.
        """
        # Get feature columns
        self.feature_columns = get_feature_columns(df)

        # Separate features and labels
        mask = df["label"].notna()
        X = df.loc[mask, self.feature_columns].values
        y = df.loc[mask, "label"].values.astype(int)

        if len(X) < 100:
            logger.warning("Insufficient training data: %d samples (need 100+)", len(X))
            return {"error": "Insufficient data", "samples": len(X)}

        # Train
        self.model.fit(X, y)
        self.is_trained = True

        # Training accuracy (on training set — informational only)
        train_pred = self.model.predict(X)
        self.training_accuracy = (train_pred == y).mean()

        metrics = {
            "samples": len(X),
            "features": len(self.feature_columns),
            "train_accuracy": self.training_accuracy,
            "class_balance": y.mean(),
        }

        logger.info(
            "Model trained: %d samples, %d features, train_acc=%.3f",
            metrics["samples"], metrics["features"], metrics["train_accuracy"],
        )
        return metrics

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict probability of CALL (class 1) for each row.

        Returns array of probabilities [0.0, 1.0].
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        X = df[self.feature_columns].values
        probas = self.model.predict_proba(X)[:, 1]
        return probas

    def predict_latest(self, df: pd.DataFrame) -> Tuple[float, str]:
        """
        Predict for the most recent candle.

        Returns:
            (probability, direction): e.g., (0.72, "CALL")
        """
        if not self.is_trained:
            return 0.5, "SKIP"

        latest = df.iloc[[-1]]
        prob = self.predict_proba(latest)[0]

        if prob > MC.confidence_threshold:
            return prob, "CALL"
        elif (1 - prob) > MC.confidence_threshold:
            return 1 - prob, "PUT"
        else:
            return max(prob, 1 - prob), "SKIP"

    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Return top N most important features."""
        if not self.is_trained:
            return pd.DataFrame()

        if hasattr(self.model, "feature_importances_"):
            importance = self.model.feature_importances_
        else:
            return pd.DataFrame()

        fi = pd.DataFrame({
            "feature": self.feature_columns,
            "importance": importance,
        }).sort_values("importance", ascending=False)

        return fi.head(top_n)

    def save(self, path: str = "models/signal_model.pkl") -> None:
        """Persist model to disk."""
        save_path = Path(settings.project_root) / path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": self.model,
            "feature_columns": self.feature_columns,
            "model_type": self.model_type,
            "training_accuracy": self.training_accuracy,
        }, save_path)
        logger.info("Model saved to %s", save_path)

    def load(self, path: str = "models/signal_model.pkl") -> None:
        """Load model from disk."""
        load_path = Path(settings.project_root) / path
        if not load_path.exists():
            raise FileNotFoundError(f"No model found at {load_path}")

        data = joblib.load(load_path)
        self.model = data["model"]
        self.feature_columns = data["feature_columns"]
        self.model_type = data["model_type"]
        self.training_accuracy = data.get("training_accuracy", 0)
        self.is_trained = True
        logger.info("Model loaded from %s", load_path)
