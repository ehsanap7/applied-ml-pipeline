import logging

import pandas as pd
from zenml import step

from applied_ml_pipeline.outlier_detection import OutlierDetector, ZScoreOutlierDetection

logger = logging.getLogger(__name__)


@step
def outlier_detection_step(df: pd.DataFrame, column_name: str) -> pd.DataFrame:
    """As in the course: Z-score runs on every numeric column, column_name is only validated."""
    if column_name not in df.columns:
        raise ValueError(f"Column '{column_name}' does not exist in the DataFrame.")
    logger.info("Starting outlier detection step with DataFrame of shape: %s", df.shape)

    df_numeric = df.select_dtypes(include=[int, float])
    outlier_detector = OutlierDetector(ZScoreOutlierDetection(threshold=3))
    df_cleaned = outlier_detector.handle_outliers(df_numeric, method="remove")
    logger.info("Kept %d of %d rows.", len(df_cleaned), len(df_numeric))
    return df_cleaned
