from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from applied_ml_pipeline.model_building import (
    LinearRegressionStrategy,
    ModelBuilder,
    ModelBuildingStrategy,
)
from applied_ml_pipeline.steps import model_building_step as step_module
from applied_ml_pipeline.steps.model_building_step import build_pipeline, model_building_step


@pytest.fixture
def X_train() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Gr Liv Area": [1000.0, 1500.0, np.nan, 2500.0, 3000.0],
            "Overall Qual": [4.0, 5.0, 6.0, 7.0, 8.0],
            "Neighborhood": ["NAmes", "OldTown", "NAmes", None, "Edwards"],
        }
    )


@pytest.fixture
def y_train() -> pd.Series:
    return pd.Series([100.0, 150.0, 200.0, 250.0, 300.0], name="SalePrice")


class FakeMlflow:
    def __init__(self, active: bool) -> None:
        self.calls: list[str] = []
        self._active = active
        self.sklearn = SimpleNamespace(autolog=lambda: self.calls.append("autolog"))

    def active_run(self) -> object | None:
        return object() if self._active else None

    def start_run(self) -> None:
        self.calls.append("start_run")

    def end_run(self) -> None:
        self.calls.append("end_run")


def test_linear_regression_strategy_fits_scaled_regression(y_train: pd.Series) -> None:
    X = pd.DataFrame({"Gr Liv Area": [1000.0, 1500.0, 2000.0, 2500.0, 3000.0]})
    model = LinearRegressionStrategy().build_and_train_model(X, y_train)
    assert list(model.named_steps) == ["scaler", "model"]
    assert model.predict(pd.DataFrame({"Gr Liv Area": [3500.0]}))[0] == pytest.approx(350.0)


def test_linear_regression_strategy_rejects_wrong_types(y_train: pd.Series) -> None:
    with pytest.raises(TypeError, match="X_train"):
        LinearRegressionStrategy().build_and_train_model([[1.0]], y_train)


def test_model_builder_delegates_to_strategy(y_train: pd.Series) -> None:
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
    assert isinstance(ModelBuilder(LinearRegressionStrategy()).build_model(X, y_train), Pipeline)


def test_strategy_interface_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        ModelBuildingStrategy()


def test_build_pipeline_routes_columns_by_type(X_train: pd.DataFrame, y_train: pd.Series) -> None:
    pipeline = build_pipeline(X_train).fit(X_train, y_train)
    names = pipeline.named_steps["preprocessor"].get_feature_names_out().tolist()
    assert names[:2] == ["num__Gr Liv Area", "num__Overall Qual"]
    assert "cat__Neighborhood_OldTown" in names
    assert len(pipeline.predict(X_train)) == len(X_train)


def test_step_trains_pipeline_and_ends_its_own_run(
    X_train: pd.DataFrame, y_train: pd.Series, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeMlflow(active=False)
    monkeypatch.setattr(step_module, "mlflow", fake)
    pipeline = model_building_step.entrypoint(X_train, y_train)
    assert fake.calls == ["start_run", "autolog", "end_run"]
    assert len(pipeline.predict(X_train)) == len(X_train)


def test_step_leaves_an_existing_run_open(
    X_train: pd.DataFrame, y_train: pd.Series, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeMlflow(active=True)
    monkeypatch.setattr(step_module, "mlflow", fake)
    model_building_step.entrypoint(X_train, y_train)
    assert fake.calls == ["autolog"]
