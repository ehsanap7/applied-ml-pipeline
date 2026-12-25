"""Evaluate a trained regression model on test data."""

import logging
from abc import ABC, abstractmethod

import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.metrics import mean_squared_error, r2_score

logger = logging.getLogger(__name__)


class ModelEvaluationStrategy(ABC):
    @abstractmethod
    def evaluate_model(
        self, model: RegressorMixin, X_test: pd.DataFrame, y_test: pd.Series
    ) -> dict[str, float]: ...


class RegressionModelEvaluationStrategy(ModelEvaluationStrategy):
    def evaluate_model(
        self, model: RegressorMixin, X_test: pd.DataFrame, y_test: pd.Series
    ) -> dict[str, float]:
        logger.info("Predicting using the trained model.")
        y_pred = model.predict(X_test)
        metrics = {
            "Mean Squared Error": float(mean_squared_error(y_test, y_pred)),
            "R-Squared": float(r2_score(y_test, y_pred)),
        }
        logger.info("Model Evaluation Metrics: %s", metrics)
        return metrics


class ModelEvaluator:
    def __init__(self, strategy: ModelEvaluationStrategy) -> None:
        self._strategy = strategy

    def set_strategy(self, strategy: ModelEvaluationStrategy) -> None:
        logger.info("Switching model evaluation strategy.")
        self._strategy = strategy

    def evaluate(
        self, model: RegressorMixin, X_test: pd.DataFrame, y_test: pd.Series
    ) -> dict[str, float]:
        return self._strategy.evaluate_model(model, X_test, y_test)
