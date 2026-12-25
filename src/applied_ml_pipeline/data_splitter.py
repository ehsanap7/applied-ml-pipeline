"""Split a DataFrame into training and test sets for a given target column."""

import logging
from abc import ABC, abstractmethod

import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

SplitData = tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]


class DataSplittingStrategy(ABC):
    @abstractmethod
    def split_data(self, df: pd.DataFrame, target_column: str) -> SplitData:
        """Return X_train, X_test, y_train, y_test."""


class SimpleTrainTestSplitStrategy(DataSplittingStrategy):
    def __init__(self, test_size: float = 0.2, random_state: int = 42) -> None:
        self.test_size = test_size
        self.random_state = random_state

    def split_data(self, df: pd.DataFrame, target_column: str) -> SplitData:
        logger.info("Performing simple train-test split.")
        X = df.drop(columns=[target_column])
        y = df[target_column]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        return X_train, X_test, y_train, y_test


class DataSplitter:
    def __init__(self, strategy: DataSplittingStrategy) -> None:
        self._strategy = strategy

    def set_strategy(self, strategy: DataSplittingStrategy) -> None:
        logger.info("Switching data splitting strategy.")
        self._strategy = strategy

    def split(self, df: pd.DataFrame, target_column: str) -> SplitData:
        return self._strategy.split_data(df, target_column)
