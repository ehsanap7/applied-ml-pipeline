"""Univariate analysis: plot the distribution of one feature, numerical or categorical."""

from abc import ABC, abstractmethod

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


class UnivariateAnalysisStrategy(ABC):
    @abstractmethod
    def analyze(self, df: pd.DataFrame, feature: str) -> None: ...


class NumericalUnivariateAnalysis(UnivariateAnalysisStrategy):
    def analyze(self, df: pd.DataFrame, feature: str) -> None:
        """Histogram with a KDE curve."""
        plt.figure(figsize=(10, 6))
        sns.histplot(df[feature], kde=True, bins=30)
        plt.title(f"Distribution of {feature}")
        plt.xlabel(feature)
        plt.ylabel("Frequency")
        plt.show()


class CategoricalUnivariateAnalysis(UnivariateAnalysisStrategy):
    def analyze(self, df: pd.DataFrame, feature: str) -> None:
        """Bar per category with its count."""
        plt.figure(figsize=(10, 6))
        sns.countplot(x=feature, data=df, hue=feature, palette="muted", legend=False)
        plt.title(f"Distribution of {feature}")
        plt.xlabel(feature)
        plt.ylabel("Count")
        plt.xticks(rotation=45)
        plt.show()


class UnivariateAnalyzer:
    def __init__(self, strategy: UnivariateAnalysisStrategy) -> None:
        self._strategy = strategy

    def set_strategy(self, strategy: UnivariateAnalysisStrategy) -> None:
        self._strategy = strategy

    def execute_analysis(self, df: pd.DataFrame, feature: str) -> None:
        self._strategy.analyze(df, feature)


if __name__ == "__main__":
    df = pd.read_csv("extracted_data/AmesHousing.csv")

    analyzer = UnivariateAnalyzer(NumericalUnivariateAnalysis())
    analyzer.execute_analysis(df, "SalePrice")

    analyzer.set_strategy(CategoricalUnivariateAnalysis())
    analyzer.execute_analysis(df, "Neighborhood")
