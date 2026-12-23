import numpy as np
import pandas as pd
import pytest

from applied_ml_pipeline.feature_engineering import (
    FeatureEngineer,
    FeatureEngineeringStrategy,
    LogTransformation,
    MinMaxScaling,
    OneHotEncoding,
    StandardScaling,
)
from applied_ml_pipeline.steps.feature_engineering_step import feature_engineering_step


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SalePrice": [0.0, 100_000.0, 200_000.0, 300_000.0],
            "Gr Liv Area": [800.0, 1200.0, 1600.0, 2000.0],
            "Neighborhood": ["NAmes", "OldTown", "NAmes", "Edwards"],
        }
    )


def test_log_transformation_applies_log1p(df: pd.DataFrame) -> None:
    result = LogTransformation(["SalePrice"]).apply_transformation(df)
    assert result.loc[0, "SalePrice"] == 0.0
    assert result.loc[1, "SalePrice"] == pytest.approx(np.log(100_001))
    assert result["Gr Liv Area"].equals(df["Gr Liv Area"])


def test_standard_scaling_gives_zero_mean_unit_variance(df: pd.DataFrame) -> None:
    result = StandardScaling(["Gr Liv Area"]).apply_transformation(df)
    assert result["Gr Liv Area"].mean() == pytest.approx(0.0)
    assert result["Gr Liv Area"].std(ddof=0) == pytest.approx(1.0)


def test_minmax_scaling_maps_to_range(df: pd.DataFrame) -> None:
    result = MinMaxScaling(["Gr Liv Area"], feature_range=(0, 10)).apply_transformation(df)
    assert result["Gr Liv Area"].tolist() == pytest.approx([0.0, 10 / 3, 20 / 3, 10.0])


def test_onehot_encoding_drops_first_category(df: pd.DataFrame) -> None:
    result = OneHotEncoding(["Neighborhood"]).apply_transformation(df)
    assert "Neighborhood" not in result.columns
    assert [c for c in result.columns if c.startswith("Neighborhood_")] == [
        "Neighborhood_NAmes",
        "Neighborhood_OldTown",
    ]
    assert result["Neighborhood_OldTown"].tolist() == [0.0, 1.0, 0.0, 0.0]


def test_transformations_do_not_modify_input(df: pd.DataFrame) -> None:
    original = df.copy()
    LogTransformation(["SalePrice"]).apply_transformation(df)
    StandardScaling(["Gr Liv Area"]).apply_transformation(df)
    pd.testing.assert_frame_equal(df, original)


def test_engineer_switches_strategy(df: pd.DataFrame) -> None:
    engineer = FeatureEngineer(LogTransformation(["SalePrice"]))
    engineer.set_strategy(MinMaxScaling(["SalePrice"]))
    assert engineer.apply_feature_engineering(df)["SalePrice"].max() == 1.0


def test_strategy_interface_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        FeatureEngineeringStrategy()


@pytest.mark.parametrize(
    "strategy", ["log", "standard_scaling", "minmax_scaling", "onehot_encoding"]
)
def test_step_supports_each_strategy(df: pd.DataFrame, strategy: str) -> None:
    features = ["Neighborhood"] if strategy == "onehot_encoding" else ["Gr Liv Area"]
    result = feature_engineering_step.entrypoint(df, strategy=strategy, features=features)
    assert len(result) == len(df)


def test_step_without_features_returns_data_unchanged(df: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(feature_engineering_step.entrypoint(df), df)


def test_step_rejects_unknown_strategy(df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        feature_engineering_step.entrypoint(df, strategy="pca", features=["SalePrice"])
