"""Feature engineering: log transform, scaling and one-hot encoding, one strategy each."""

import logging
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)


class FeatureEngineeringStrategy(ABC):
    @abstractmethod
    def apply_transformation(self, df: pd.DataFrame) -> pd.DataFrame: ...


class LogTransformation(FeatureEngineeringStrategy):
    def __init__(self, features: list[str]) -> None:
        self.features = features

    def apply_transformation(self, df: pd.DataFrame) -> pd.DataFrame:
        """Uses log1p, i.e. log(1 + x), so zero values stay valid."""
        logger.info("Applying log transformation to features: %s", self.features)
        df_transformed = df.copy()
        for feature in self.features:
            df_transformed[feature] = np.log1p(df[feature])
        return df_transformed


class StandardScaling(FeatureEngineeringStrategy):
    def __init__(self, features: list[str]) -> None:
        self.features = features
        self.scaler = StandardScaler()

    def apply_transformation(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Applying standard scaling to features: %s", self.features)
        df_transformed = df.copy()
        df_transformed[self.features] = self.scaler.fit_transform(df[self.features])
        return df_transformed


class MinMaxScaling(FeatureEngineeringStrategy):
    def __init__(self, features: list[str], feature_range: tuple[int, int] = (0, 1)) -> None:
        self.features = features
        self.scaler = MinMaxScaler(feature_range=feature_range)

    def apply_transformation(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info(
            "Applying Min-Max scaling to features: %s with range %s",
            self.features,
            self.scaler.feature_range,
        )
        df_transformed = df.copy()
        df_transformed[self.features] = self.scaler.fit_transform(df[self.features])
        return df_transformed


class OneHotEncoding(FeatureEngineeringStrategy):
    def __init__(self, features: list[str]) -> None:
        self.features = features
        self.encoder = OneHotEncoder(sparse_output=False, drop="first")

    def apply_transformation(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replaces each feature with 0/1 columns, dropping the first category of each."""
        logger.info("Applying one-hot encoding to features: %s", self.features)
        encoded_df = pd.DataFrame(
            self.encoder.fit_transform(df[self.features]),
            columns=self.encoder.get_feature_names_out(self.features),
        )
        df_transformed = df.drop(columns=self.features).reset_index(drop=True)
        return pd.concat([df_transformed, encoded_df], axis=1)


class FeatureEngineer:
    def __init__(self, strategy: FeatureEngineeringStrategy) -> None:
        self._strategy = strategy

    def set_strategy(self, strategy: FeatureEngineeringStrategy) -> None:
        logger.info("Switching feature engineering strategy.")
        self._strategy = strategy

    def apply_feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._strategy.apply_transformation(df)
