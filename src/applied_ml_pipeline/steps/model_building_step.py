import logging
from typing import Annotated

import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from zenml import ArtifactConfig, Model, step
from zenml.enums import ArtifactType

logger = logging.getLogger(__name__)

model = Model(
    name="prices_predictor",
    license="Apache 2.0",
    description="Price prediction model for houses.",
)


def build_pipeline(X_train: pd.DataFrame) -> Pipeline:
    """Impute and one-hot encode by column type, then fit a linear regression."""
    categorical_cols = X_train.select_dtypes(include=["object", "category"]).columns
    numerical_cols = X_train.select_dtypes(exclude=["object", "category"]).columns
    logger.info("Categorical columns: %s", categorical_cols.tolist())
    logger.info("Numerical columns: %s", numerical_cols.tolist())

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="mean"), numerical_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", LinearRegression())])


@step(enable_cache=False, model=model)
def model_building_step(
    X_train: pd.DataFrame, y_train: pd.Series
) -> Annotated[Pipeline, ArtifactConfig(name="sklearn_pipeline", artifact_type=ArtifactType.MODEL)]:
    """The MLflow experiment tracker is attached by the pipeline configuration, not here."""
    pipeline = build_pipeline(X_train)

    started_run = mlflow.active_run() is None
    if started_run:
        mlflow.start_run()
    try:
        mlflow.sklearn.autolog()
        logger.info("Building and training the Linear Regression model.")
        pipeline.fit(X_train, y_train)
    finally:
        if started_run:
            mlflow.end_run()

    expected_columns = pipeline.named_steps["preprocessor"].get_feature_names_out().tolist()
    logger.info("Model expects the following columns: %s", expected_columns)
    return pipeline
