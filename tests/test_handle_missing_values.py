import warnings

import numpy as np
import pandas as pd
import pytest

from applied_ml_pipeline.handle_missing_values import (
    DropMissingValuesStrategy,
    FillMissingValuesStrategy,
    MissingValueHandler,
    MissingValueHandlingStrategy,
)
from applied_ml_pipeline.steps.handle_missing_values_step import handle_missing_values_step


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Lot Frontage": [60.0, np.nan, 80.0, 100.0],
            "Garage Type": ["Attchd", None, "Attchd", "Detchd"],
            "SalePrice": [100_000, 150_000, 200_000, 250_000],
        }
    )


def test_drop_removes_rows_with_any_missing_value(df: pd.DataFrame) -> None:
    result = DropMissingValuesStrategy(axis=0).handle(df)
    assert list(result.index) == [0, 2, 3]


def test_drop_with_thresh_keeps_rows_with_enough_values(df: pd.DataFrame) -> None:
    result = DropMissingValuesStrategy(axis=0, thresh=1).handle(df)
    assert len(result) == 4


@pytest.mark.parametrize(("method", "expected"), [("mean", 80.0), ("median", 80.0)])
def test_mean_and_median_fill_numeric_columns_only(
    df: pd.DataFrame, method: str, expected: float
) -> None:
    result = FillMissingValuesStrategy(method=method).handle(df)
    assert result.loc[1, "Lot Frontage"] == expected
    assert pd.isna(result.loc[1, "Garage Type"])


def test_mode_fills_every_column_without_chained_assignment_warning(df: pd.DataFrame) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = FillMissingValuesStrategy(method="mode").handle(df)
    assert result.loc[1, "Garage Type"] == "Attchd"
    assert result.isna().sum().sum() == 0


def test_constant_fills_with_given_value(df: pd.DataFrame) -> None:
    result = FillMissingValuesStrategy(method="constant", fill_value="Missing").handle(df)
    assert result.loc[1, "Garage Type"] == "Missing"


def test_fill_does_not_modify_input(df: pd.DataFrame) -> None:
    FillMissingValuesStrategy(method="mean").handle(df)
    assert pd.isna(df.loc[1, "Lot Frontage"])


def test_unknown_fill_method_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown fill method"):
        FillMissingValuesStrategy(method="interpolate")


def test_constant_without_fill_value_is_rejected() -> None:
    with pytest.raises(ValueError, match="fill_value"):
        FillMissingValuesStrategy(method="constant")


def test_handler_switches_strategy(df: pd.DataFrame) -> None:
    handler = MissingValueHandler(DropMissingValuesStrategy())
    handler.set_strategy(FillMissingValuesStrategy(method="mode"))
    assert len(handler.handle_missing_values(df)) == 4


def test_strategy_interface_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        MissingValueHandlingStrategy()


@pytest.mark.parametrize(("strategy", "rows"), [("drop", 3), ("mean", 4), ("mode", 4)])
def test_step_applies_requested_strategy(df: pd.DataFrame, strategy: str, rows: int) -> None:
    assert len(handle_missing_values_step.entrypoint(df, strategy=strategy)) == rows


def test_step_passes_fill_value_for_constant(df: pd.DataFrame) -> None:
    result = handle_missing_values_step.entrypoint(df, strategy="constant", fill_value=0)
    assert result.loc[1, "Lot Frontage"] == 0


def test_step_rejects_unknown_strategy(df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        handle_missing_values_step.entrypoint(df, strategy="magic")
