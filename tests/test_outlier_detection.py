import matplotlib.pyplot as plt
import pandas as pd
import pytest

from applied_ml_pipeline.outlier_detection import (
    IQROutlierDetection,
    OutlierDetectionStrategy,
    OutlierDetector,
    ZScoreOutlierDetection,
)
from applied_ml_pipeline.steps.outlier_detection_step import outlier_detection_step


@pytest.fixture
def df() -> pd.DataFrame:
    prices = [100.0] * 20 + [1000.0]
    return pd.DataFrame({"SalePrice": prices, "Gr Liv Area": [1500.0] * 21})


def test_zscore_flags_value_beyond_threshold(df: pd.DataFrame) -> None:
    outliers = ZScoreOutlierDetection(threshold=3).detect_outliers(df)
    assert outliers["SalePrice"].tolist() == [False] * 20 + [True]


def test_zscore_ignores_constant_columns(df: pd.DataFrame) -> None:
    assert not ZScoreOutlierDetection().detect_outliers(df)["Gr Liv Area"].any()


def test_iqr_flags_value_outside_fences() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 100.0]})
    assert IQROutlierDetection().detect_outliers(df)["x"].tolist() == [False] * 4 + [True]


def test_remove_drops_rows_with_any_outlier(df: pd.DataFrame) -> None:
    result = OutlierDetector(ZScoreOutlierDetection()).handle_outliers(df, method="remove")
    assert len(result) == 20
    assert result["SalePrice"].max() == 100.0


def test_cap_keeps_rows_and_clips_to_percentiles(df: pd.DataFrame) -> None:
    result = OutlierDetector(ZScoreOutlierDetection()).handle_outliers(df, method="cap")
    assert len(result) == len(df)
    assert result["SalePrice"].max() == pytest.approx(df["SalePrice"].quantile(0.99))


def test_unknown_handling_method_is_rejected(df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Unknown outlier handling method"):
        OutlierDetector(ZScoreOutlierDetection()).handle_outliers(df, method="winsorize")


def test_detector_switches_strategy() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 100.0]})
    detector = OutlierDetector(ZScoreOutlierDetection(threshold=3))
    assert not detector.detect_outliers(df)["x"].any()
    detector.set_strategy(IQROutlierDetection())
    assert detector.detect_outliers(df)["x"].any()


def test_visualize_draws_one_boxplot_per_feature(
    df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    titles: list[str] = []
    monkeypatch.setattr(plt, "show", lambda: titles.append(plt.gca().get_title()))
    OutlierDetector(ZScoreOutlierDetection()).visualize_outliers(df, ["SalePrice", "Gr Liv Area"])
    assert titles == ["Boxplot of SalePrice", "Boxplot of Gr Liv Area"]


def test_strategy_interface_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        OutlierDetectionStrategy()


def test_step_removes_outliers_and_keeps_numeric_columns_only(df: pd.DataFrame) -> None:
    df["Neighborhood"] = "NAmes"
    result = outlier_detection_step.entrypoint(df, column_name="SalePrice")
    assert len(result) == 20
    assert list(result.columns) == ["SalePrice", "Gr Liv Area"]


def test_step_rejects_missing_column(df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        outlier_detection_step.entrypoint(df, column_name="Price")
