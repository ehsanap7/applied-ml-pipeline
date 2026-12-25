import logging
from typing import Annotated

import pandas as pd
from sklearn.pipeline import Pipeline
from zenml import step

from applied_ml_pipeline.model_evaluator import ModelEvaluator, RegressionModelEvaluationStrategy

logger = logging.getLogger(__name__)


@step(enable_cache=False)
def model_evaluator_step(
    trained_model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> tuple[Annotated[dict[str, float], "evaluation_metrics"], Annotated[float, "mse"]]:
    """Apply the fitted preprocessing to the test data, then score the regression model."""
    logger.info("Applying the same preprocessing to the test data.")
    X_test_processed = trained_model.named_steps["preprocessor"].transform(X_test)

    evaluator = ModelEvaluator(strategy=RegressionModelEvaluationStrategy())
    evaluation_metrics = evaluator.evaluate(
        trained_model.named_steps["model"], X_test_processed, y_test
    )
    return evaluation_metrics, evaluation_metrics["Mean Squared Error"]
