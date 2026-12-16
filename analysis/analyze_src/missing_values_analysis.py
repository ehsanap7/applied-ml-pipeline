"""Missing values analysis: count gaps per column, then show where they are in a heatmap."""

from abc import ABC, abstractmethod

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


class MissingValuesAnalysisTemplate(ABC):
    def analyze(self, df: pd.DataFrame) -> None:
        """Template method: always identify first, then visualize."""
        self.identify_missing_values(df)
        self.visualize_missing_values(df)

    @abstractmethod
    def identify_missing_values(self, df: pd.DataFrame) -> None: ...

    @abstractmethod
    def visualize_missing_values(self, df: pd.DataFrame) -> None: ...


class SimpleMissingValuesAnalysis(MissingValuesAnalysisTemplate):
    def identify_missing_values(self, df: pd.DataFrame) -> None:
        print("\nMissing Values Count by Column:")
        missing_values = df.isnull().sum()
        print(missing_values[missing_values > 0])

    def visualize_missing_values(self, df: pd.DataFrame) -> None:
        print("\nVisualizing Missing Values...")
        plt.figure(figsize=(12, 8))
        sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
        plt.title("Missing Values Heatmap")
        plt.show()


if __name__ == "__main__":
    df = pd.read_csv("extracted_data/AmesHousing.csv")
    SimpleMissingValuesAnalysis().analyze(df)
