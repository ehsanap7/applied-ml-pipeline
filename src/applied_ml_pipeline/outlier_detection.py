"""Outlier detection with Z-score or IQR, then removal, capping or a box plot per feature."""

import logging
from abc import ABC, abstractmethod

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)


class OutlierDetectionStrategy(ABC):
    @abstractmethod
    def detect_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a boolean DataFrame of the same shape, True where a value is an outlier."""


class ZScoreOutlierDetection(OutlierDetectionStrategy):
    def __init__(self, threshold: float = 3) -> None:
        self.threshold = threshold

    def detect_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Detecting outliers using the Z-score method, threshold %s.", self.threshold)
        z_scores = np.abs((df - df.mean()) / df.std())
        return z_scores > self.threshold


class IQROutlierDetection(OutlierDetectionStrategy):
    def detect_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Detecting outliers using the IQR method.")
        q1 = df.quantile(0.25)
        q3 = df.quantile(0.75)
        iqr = q3 - q1
        return (df < (q1 - 1.5 * iqr)) | (df > (q3 + 1.5 * iqr))


class OutlierDetector:
    def __init__(self, strategy: OutlierDetectionStrategy) -> None:
        self._strategy = strategy

    def set_strategy(self, strategy: OutlierDetectionStrategy) -> None:
        logger.info("Switching outlier detection strategy.")
        self._strategy = strategy

    def detect_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._strategy.detect_outliers(df)

    def handle_outliers(self, df: pd.DataFrame, method: str = "remove") -> pd.DataFrame:
        """Remove rows with an outlier in any column, or cap values at the 1st/99th percentile."""
        if method == "remove":
            outliers = self.detect_outliers(df)
            logger.info("Removing outliers from the dataset.")
            return df[(~outliers).all(axis=1)]
        if method == "cap":
            logger.info("Capping outliers in the dataset.")
            return df.clip(lower=df.quantile(0.01), upper=df.quantile(0.99), axis=1)
        raise ValueError(f"Unknown outlier handling method: {method!r}")

    def visualize_outliers(self, df: pd.DataFrame, features: list[str]) -> None:
        logger.info("Visualizing outliers for features: %s", features)
        for feature in features:
            plt.figure(figsize=(10, 6))
            sns.boxplot(x=df[feature])
            plt.title(f"Boxplot of {feature}")
            plt.show()
