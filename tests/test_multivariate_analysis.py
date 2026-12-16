import matplotlib.pyplot as plt
import pandas as pd
import pytest
from analysis.analyze_src.multivariate_analysis import (
    MultivariateAnalysisTemplate,
    SimpleMultivariateAnalysis,
)


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SalePrice": [100_000, 150_000, 170_000, 250_000, 600_000],
            "Gr Liv Area": [800, 1200, 1500, 2000, 4500],
            "Overall Qual": [4, 5, 5, 7, 10],
        }
    )


@pytest.fixture
def shown(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    titles: list[str] = []

    def record_current_figure() -> None:
        fig = plt.gcf()
        titles.append(fig.get_suptitle() or fig.axes[0].get_title())

    monkeypatch.setattr(plt, "show", record_current_figure)
    return titles


def test_heatmap_annotates_every_correlation(df: pd.DataFrame, shown: list[str]) -> None:
    SimpleMultivariateAnalysis().generate_correlation_heatmap(df)
    labels = [text.get_text() for text in plt.gcf().axes[0].texts]
    assert len(labels) == 9
    assert labels.count("1.00") >= 3
    assert shown == ["Correlation Heatmap"]


def test_pairplot_draws_grid_of_all_feature_pairs(df: pd.DataFrame, shown: list[str]) -> None:
    SimpleMultivariateAnalysis().generate_pairplot(df)
    grid_cells = {ax.get_subplotspec().get_geometry() for ax in plt.gcf().axes}
    assert len(grid_cells) == 9
    assert shown == ["Pair Plot of Selected Features"]


def test_analyze_draws_heatmap_then_pairplot(df: pd.DataFrame, shown: list[str]) -> None:
    SimpleMultivariateAnalysis().analyze(df)
    assert shown == ["Correlation Heatmap", "Pair Plot of Selected Features"]


def test_template_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        MultivariateAnalysisTemplate()
