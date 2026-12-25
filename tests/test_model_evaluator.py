import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from applied_ml_pipeline.model_evaluator import (
    ModelEvaluationStrategy,
    ModelEvaluator,
    RegressionModelEvaluationStrategy,
)
from applied_ml_pipeline.steps.model_building_step import build_pipeline
from applied_ml_pipeline.steps.model_evaluator_step import model_evaluator_step


class ConstantModel:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, X: pd.DataFrame) -> list[float]:
        return [self.value] * len(X)


@pytest.fixture
def X() -> pd.DataFrame:
    return pd.DataFrame({"Gr Liv Area": [1.0, 2.0, 3.0, 4.0]})


@pytest.fixture
def y() -> pd.Series:
    return pd.Series([2.0, 4.0, 6.0, 8.0], name="SalePrice")


def test_perfect_model_has_zero_error_and_r2_of_one(X: pd.DataFrame, y: pd.Series) -> None:
    model = LinearRegression().fit(X, y)
    metrics = RegressionModelEvaluationStrategy().evaluate_model(model, X, y)
    assert metrics["Mean Squared Error"] == pytest.approx(0.0)
    assert metrics["R-Squared"] == pytest.approx(1.0)


def test_predicting_the_mean_gives_r2_of_zero(X: pd.DataFrame, y: pd.Series) -> None:
    metrics = RegressionModelEvaluationStrategy().evaluate_model(ConstantModel(5.0), X, y)
    assert metrics["Mean Squared Error"] == pytest.approx(5.0)
    assert metrics["R-Squared"] == pytest.approx(0.0)


def test_evaluator_delegates_to_strategy(X: pd.DataFrame, y: pd.Series) -> None:
    evaluator = ModelEvaluator(RegressionModelEvaluationStrategy())
    evaluator.set_strategy(RegressionModelEvaluationStrategy())
    assert set(evaluator.evaluate(ConstantModel(5.0), X, y)) == {"Mean Squared Error", "R-Squared"}


def test_strategy_interface_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        ModelEvaluationStrategy()


def test_step_scores_trained_pipeline_on_test_data(X: pd.DataFrame, y: pd.Series) -> None:
    pipeline = build_pipeline(X).fit(X, y)
    metrics, mse = model_evaluator_step.entrypoint(pipeline, X, y)
    assert mse == metrics["Mean Squared Error"] == pytest.approx(0.0)
    assert metrics["R-Squared"] == pytest.approx(1.0)
