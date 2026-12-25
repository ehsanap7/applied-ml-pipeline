from typing import Annotated

import pandas as pd
from zenml import step

from applied_ml_pipeline.data_splitter import DataSplitter, SimpleTrainTestSplitStrategy


@step
def data_splitter_step(
    df: pd.DataFrame, target_column: str
) -> tuple[
    Annotated[pd.DataFrame, "X_train"],
    Annotated[pd.DataFrame, "X_test"],
    Annotated[pd.Series, "y_train"],
    Annotated[pd.Series, "y_test"],
]:
    splitter = DataSplitter(strategy=SimpleTrainTestSplitStrategy())
    X_train, X_test, y_train, y_test = splitter.split(df, target_column)
    return X_train, X_test, y_train, y_test
