import warnings

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from analysis.analyze_src.univariate_analysis import (
    CategoricalUnivariateAnalysis,
    NumericalUnivariateAnalysis,
    UnivariateAnalysisStrategy,
    UnivariateAnalyzer,
)


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SalePrice": [100_000, 150_000, 200_000, 250_000, 900_000],
            "Neighborhood": ["NAmes", "NAmes", "NAmes", "OldTown", "Edwards"],
        }
    )


@pytest.fixture
def shown(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    calls: list[bool] = []
    monkeypatch.setattr(plt, "show", lambda: calls.append(True))
    return calls


def test_numerical_analysis_draws_histogram_with_kde(df: pd.DataFrame, shown: list[bool]) -> None:
    NumericalUnivariateAnalysis().analyze(df, "SalePrice")
    ax = plt.gca()
    assert ax.get_title() == "Distribution of SalePrice"
    assert ax.get_ylabel() == "Frequency"
    assert len(ax.patches) == 30
    assert len(ax.lines) == 1
    assert shown == [True]


def test_categorical_analysis_draws_one_bar_per_category(
    df: pd.DataFrame, shown: list[bool]
) -> None:
    CategoricalUnivariateAnalysis().analyze(df, "Neighborhood")
    ax = plt.gca()
    heights = sorted(bar.get_height() for bar in ax.patches if bar.get_height() > 0)
    assert heights == [1, 1, 3]
    assert ax.get_legend() is None
    assert shown == [True]


def test_categorical_analysis_has_no_seaborn_deprecation_warning(
    df: pd.DataFrame, shown: list[bool]
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        CategoricalUnivariateAnalysis().analyze(df, "Neighborhood")


def test_analyzer_switches_strategy(df: pd.DataFrame, shown: list[bool]) -> None:
    analyzer = UnivariateAnalyzer(NumericalUnivariateAnalysis())
    analyzer.set_strategy(CategoricalUnivariateAnalysis())
    analyzer.execute_analysis(df, "Neighborhood")
    assert plt.gca().get_ylabel() == "Count"


def test_strategy_interface_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        UnivariateAnalysisStrategy()
