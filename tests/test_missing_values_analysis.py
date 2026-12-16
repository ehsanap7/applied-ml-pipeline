import matplotlib.pyplot as plt
import pandas as pd
import pytest
from analysis.analyze_src.missing_values_analysis import (
    MissingValuesAnalysisTemplate,
    SimpleMissingValuesAnalysis,
)


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SalePrice": [100_000, 200_000, 300_000],
            "Alley": [None, "Grvl", None],
            "Garage Type": ["Attchd", None, "Detchd"],
        }
    )


@pytest.fixture
def shown(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    calls: list[bool] = []
    monkeypatch.setattr(plt, "show", lambda: calls.append(True))
    return calls


def test_identify_prints_only_columns_with_missing_values(
    df: pd.DataFrame, capsys: pytest.CaptureFixture[str]
) -> None:
    SimpleMissingValuesAnalysis().identify_missing_values(df)
    out = capsys.readouterr().out
    assert "Alley          2" in out
    assert "Garage Type    1" in out
    assert "SalePrice" not in out


def test_visualize_draws_heatmap(df: pd.DataFrame, shown: list[bool]) -> None:
    SimpleMissingValuesAnalysis().visualize_missing_values(df)
    assert plt.gca().get_title() == "Missing Values Heatmap"
    assert shown == [True]


def test_analyze_identifies_then_visualizes(
    df: pd.DataFrame, shown: list[bool], capsys: pytest.CaptureFixture[str]
) -> None:
    SimpleMissingValuesAnalysis().analyze(df)
    out = capsys.readouterr().out
    assert out.index("Missing Values Count") < out.index("Visualizing Missing Values")
    assert shown == [True]


def test_template_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        MissingValuesAnalysisTemplate()
