"""Basic data inspection: column types and summary statistics, one strategy each."""

from abc import ABC, abstractmethod

import pandas as pd


class DataInspectionStrategy(ABC):
    @abstractmethod
    def inspect(self, df: pd.DataFrame) -> None:
        """Print one kind of inspection result for the DataFrame."""


class DataTypesInspectionStrategy(DataInspectionStrategy):
    def inspect(self, df: pd.DataFrame) -> None:
        print("\nData Types and Non-null Counts:")
        df.info()


class SummaryStatisticsInspectionStrategy(DataInspectionStrategy):
    def inspect(self, df: pd.DataFrame) -> None:
        print("\nSummary Statistics (Numerical Features):")
        print(df.describe())
        print("\nSummary Statistics (Categorical Features):")
        print(df.describe(include=["O"]))


class DataInspector:
    def __init__(self, strategy: DataInspectionStrategy) -> None:
        self._strategy = strategy

    def set_strategy(self, strategy: DataInspectionStrategy) -> None:
        self._strategy = strategy

    def execute_inspection(self, df: pd.DataFrame) -> None:
        self._strategy.inspect(df)


if __name__ == "__main__":
    df = pd.read_csv("extracted_data/AmesHousing.csv")

    inspector = DataInspector(DataTypesInspectionStrategy())
    inspector.execute_inspection(df)

    inspector.set_strategy(SummaryStatisticsInspectionStrategy())
    inspector.execute_inspection(df)
