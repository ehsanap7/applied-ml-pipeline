"""Handle missing values by dropping them or filling them, one strategy each."""

import logging
from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

FILL_METHODS = ("mean", "median", "mode", "constant")


class MissingValueHandlingStrategy(ABC):
    @abstractmethod
    def handle(self, df: pd.DataFrame) -> pd.DataFrame: ...


class DropMissingValuesStrategy(MissingValueHandlingStrategy):
    def __init__(self, axis: int = 0, thresh: int | None = None) -> None:
        self.axis = axis
        self.thresh = thresh

    def handle(self, df: pd.DataFrame) -> pd.DataFrame:
        """pandas treats an explicit thresh=None as a threshold, so it is only passed when set."""
        logger.info("Dropping missing values with axis=%s and thresh=%s", self.axis, self.thresh)
        if self.thresh is None:
            return df.dropna(axis=self.axis)
        return df.dropna(axis=self.axis, thresh=self.thresh)


class FillMissingValuesStrategy(MissingValueHandlingStrategy):
    def __init__(self, method: str = "mean", fill_value: Any = None) -> None:
        if method not in FILL_METHODS:
            raise ValueError(f"Unknown fill method {method!r}, expected one of {FILL_METHODS}")
        if method == "constant" and fill_value is None:
            raise ValueError("The 'constant' method needs a fill_value")
        self.method = method
        self.fill_value = fill_value

    def handle(self, df: pd.DataFrame) -> pd.DataFrame:
        """Mean and median fill numeric columns only; mode and constant fill every column."""
        logger.info("Filling missing values using method: %s", self.method)
        df_cleaned = df.copy()
        numeric_columns = df_cleaned.select_dtypes(include="number").columns
        if self.method == "mean":
            df_cleaned[numeric_columns] = df_cleaned[numeric_columns].fillna(
                df[numeric_columns].mean()
            )
        elif self.method == "median":
            df_cleaned[numeric_columns] = df_cleaned[numeric_columns].fillna(
                df[numeric_columns].median()
            )
        elif self.method == "mode":
            for column in df_cleaned.columns:
                df_cleaned[column] = df_cleaned[column].fillna(df[column].mode().iloc[0])
        else:
            df_cleaned = df_cleaned.fillna(self.fill_value)
        return df_cleaned


class MissingValueHandler:
    def __init__(self, strategy: MissingValueHandlingStrategy) -> None:
        self._strategy = strategy

    def set_strategy(self, strategy: MissingValueHandlingStrategy) -> None:
        logger.info("Switching missing value handling strategy.")
        self._strategy = strategy

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._strategy.handle(df)
