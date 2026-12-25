import pandas as pd
import pytest

from applied_ml_pipeline.data_splitter import (
    DataSplitter,
    DataSplittingStrategy,
    SimpleTrainTestSplitStrategy,
)
from applied_ml_pipeline.steps.data_splitter_step import data_splitter_step


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Gr Liv Area": range(100, 200),
            "Overall Qual": [i % 10 + 1 for i in range(100)],
            "SalePrice": range(1000, 1100),
        }
    )


def test_split_separates_target_and_uses_test_size(df: pd.DataFrame) -> None:
    X_train, X_test, y_train, y_test = SimpleTrainTestSplitStrategy().split_data(df, "SalePrice")
    assert (len(X_train), len(X_test), len(y_train), len(y_test)) == (80, 20, 80, 20)
    assert "SalePrice" not in X_train.columns
    assert y_train.name == "SalePrice"


def test_split_keeps_features_aligned_with_target(df: pd.DataFrame) -> None:
    X_train, _, y_train, _ = SimpleTrainTestSplitStrategy().split_data(df, "SalePrice")
    assert (y_train - X_train["Gr Liv Area"] == 900).all()


def test_split_is_reproducible_with_same_seed(df: pd.DataFrame) -> None:
    first = SimpleTrainTestSplitStrategy(random_state=7).split_data(df, "SalePrice")
    second = SimpleTrainTestSplitStrategy(random_state=7).split_data(df, "SalePrice")
    assert first[1].index.equals(second[1].index)


def test_split_respects_custom_test_size(df: pd.DataFrame) -> None:
    _, X_test, _, _ = SimpleTrainTestSplitStrategy(test_size=0.3).split_data(df, "SalePrice")
    assert len(X_test) == 30


def test_splitter_switches_strategy(df: pd.DataFrame) -> None:
    splitter = DataSplitter(SimpleTrainTestSplitStrategy())
    splitter.set_strategy(SimpleTrainTestSplitStrategy(test_size=0.5))
    assert len(splitter.split(df, "SalePrice")[1]) == 50


def test_strategy_interface_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        DataSplittingStrategy()


def test_step_returns_four_named_parts(df: pd.DataFrame) -> None:
    X_train, X_test, _, y_test = data_splitter_step.entrypoint(df, target_column="SalePrice")
    assert (len(X_train), len(X_test)) == (80, 20)
    assert isinstance(y_test, pd.Series)
