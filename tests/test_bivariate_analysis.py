import matplotlib.pyplot as plt
import pandas as pd
import pytest
from analysis.analyze_src.bivariate_analysis import (
    BivariateAnalysisStrategy,
    BivariateAnalyzer,
    CategoricalVsNumericalAnalysis,
    NumericalVsNumericalAnalysis,
)


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Gr Liv Area": [800, 1200, 1500, 2000, 4500],
            "Overall Qual": [4, 5, 5, 7, 10],
            "SalePrice": [100_000, 150_000, 170_000, 250_000, 600_000],
        }
    )


@pytest.fixture
def shown(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    calls: list[bool] = []
    monkeypatch.setattr(plt, "show", lambda: calls.append(True))
    return calls


def test_numerical_vs_numerical_draws_one_point_per_row(
    df: pd.DataFrame, shown: list[bool]
) -> None:
    NumericalVsNumericalAnalysis().analyze(df, "Gr Liv Area", "SalePrice")
    ax = plt.gca()
    assert ax.get_title() == "Gr Liv Area vs SalePrice"
    assert len(ax.collections[0].get_offsets()) == len(df)
    assert shown == [True]


def test_categorical_vs_numerical_draws_one_box_per_category(
    df: pd.DataFrame, shown: list[bool]
) -> None:
    CategoricalVsNumericalAnalysis().analyze(df, "Overall Qual", "SalePrice")
    ax = plt.gca()
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["4", "5", "7", "10"]
    assert ax.get_ylabel() == "SalePrice"
    assert shown == [True]


def test_analyzer_switches_strategy(df: pd.DataFrame, shown: list[bool]) -> None:
    analyzer = BivariateAnalyzer(NumericalVsNumericalAnalysis())
    analyzer.set_strategy(CategoricalVsNumericalAnalysis())
    analyzer.execute_analysis(df, "Overall Qual", "SalePrice")
    assert len(plt.gca().get_xticklabels()) == 4


def test_strategy_interface_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        BivariateAnalysisStrategy()
