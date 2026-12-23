import pandas as pd
from zenml import step

from applied_ml_pipeline.handle_missing_values import (
    FILL_METHODS,
    DropMissingValuesStrategy,
    FillMissingValuesStrategy,
    MissingValueHandler,
)


@step
def handle_missing_values_step(
    df: pd.DataFrame, strategy: str = "mean", fill_value: str | float | None = None
) -> pd.DataFrame:
    if strategy == "drop":
        handler = MissingValueHandler(DropMissingValuesStrategy(axis=0))
    elif strategy in FILL_METHODS:
        handler = MissingValueHandler(
            FillMissingValuesStrategy(method=strategy, fill_value=fill_value)
        )
    else:
        raise ValueError(f"Unsupported missing value handling strategy: {strategy}")
    return handler.handle_missing_values(df)
