import pandas as pd
import pytest
from analysis.analyze_src.basic_data_inspection import (
    DataInspectionStrategy,
    DataInspector,
    DataTypesInspectionStrategy,
    SummaryStatisticsInspectionStrategy,
)


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SalePrice": [100_000, 200_000, 300_000],
            "Neighborhood": ["NAmes", "NAmes", "OldTown"],
            "Alley": [None, "Grvl", None],
        }
    )


def test_data_types_strategy_prints_info_without_none(
    df: pd.DataFrame, capsys: pytest.CaptureFixture[str]
) -> None:
    DataInspector(DataTypesInspectionStrategy()).execute_inspection(df)
    out = capsys.readouterr().out
    assert "Data Types and Non-null Counts" in out
    assert "SalePrice" in out
    assert "int64" in out
    assert not out.rstrip().endswith("None")


def test_summary_statistics_strategy_prints_numeric_and_categorical(
    df: pd.DataFrame, capsys: pytest.CaptureFixture[str]
) -> None:
    DataInspector(SummaryStatisticsInspectionStrategy()).execute_inspection(df)
    out = capsys.readouterr().out
    assert "mean" in out
    assert "200000" in out
    assert "top" in out
    assert "NAmes" in out


def test_set_strategy_switches_inspection(
    df: pd.DataFrame, capsys: pytest.CaptureFixture[str]
) -> None:
    inspector = DataInspector(DataTypesInspectionStrategy())
    inspector.set_strategy(SummaryStatisticsInspectionStrategy())
    inspector.execute_inspection(df)
    out = capsys.readouterr().out
    assert "Summary Statistics" in out
    assert "Data Types" not in out


def test_strategy_interface_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        DataInspectionStrategy()
