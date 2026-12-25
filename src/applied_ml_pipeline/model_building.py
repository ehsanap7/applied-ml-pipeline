"""Model building strategies; the training pipeline builds its own model in the ZenML step."""

import logging
from abc import ABC, abstractmethod

import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class ModelBuildingStrategy(ABC):
    @abstractmethod
    def build_and_train_model(
        self, X_train: pd.DataFrame, y_train: pd.Series
    ) -> RegressorMixin: ...


class LinearRegressionStrategy(ModelBuildingStrategy):
    def build_and_train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """Scale features, then fit an ordinary least squares regression."""
        if not isinstance(X_train, pd.DataFrame):
            raise TypeError("X_train must be a pandas DataFrame.")
        if not isinstance(y_train, pd.Series):
            raise TypeError("y_train must be a pandas Series.")

        logger.info("Training Linear Regression model with scaling.")
        pipeline = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
        pipeline.fit(X_train, y_train)
        return pipeline


class ModelBuilder:
    def __init__(self, strategy: ModelBuildingStrategy) -> None:
        self._strategy = strategy

    def set_strategy(self, strategy: ModelBuildingStrategy) -> None:
        logger.info("Switching model building strategy.")
        self._strategy = strategy

    def build_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> RegressorMixin:
        return self._strategy.build_and_train_model(X_train, y_train)
