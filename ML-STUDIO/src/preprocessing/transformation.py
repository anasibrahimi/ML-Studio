"""
src/preprocessing/transformation.py

Numerical scaling utilities.

IMPORTANT (data leakage): scalers must be FIT only on training data and
then used to TRANSFORM both train and test data with those same
train-derived statistics. The functions here are intentionally low-level
(fit_transform / transform are separate) so that modeling code in later
phases is forced to make that choice explicitly, rather than accidentally
fitting a scaler on the full dataset (which leaks test-set information
into training).

In notebook 04 we demonstrate these on the full synthetic dataset purely
to show *what each scaler does to the distribution* — that demo is not a
real train/test pipeline, and the notebook says so.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

ScalerName = Literal["standard", "minmax", "robust"]

_SCALER_CLASSES = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}


def get_scaler(method: ScalerName):
    """
    Return a fresh (unfit) scikit-learn scaler instance.

      - "standard": (x - mean) / std. Assumes roughly Gaussian data;
        sensitive to outliers because mean/std are themselves pulled by them.
      - "minmax":   (x - min) / (max - min), scales into [0, 1]. Very
        sensitive to outliers (a single huge value compresses everything else).
      - "robust":   (x - median) / IQR. Uses median and interquartile range
        instead of mean/std, so it resists outliers — often the better
        default for monetary columns like Price, which tend to be skewed.
    """
    if method not in _SCALER_CLASSES:
        raise ValueError(
            f"Unknown scaling method '{method}'. Expected one of {list(_SCALER_CLASSES)}."
        )
    return _SCALER_CLASSES[method]()


def fit_transform_columns(
    df: pd.DataFrame,
    columns: list[str],
    method: ScalerName = "standard",
):
    """
    Fit a scaler on the given columns of `df` and return
    (new_dataframe_with_scaled_columns, fitted_scaler).

    Use this ONLY on a training set. For a test/validation set, call
    `transform_columns` with the scaler this function returned.
    """
    scaler = get_scaler(method)
    out = df.copy()
    out[columns] = scaler.fit_transform(out[columns])
    return out, scaler


def transform_columns(df: pd.DataFrame, columns: list[str], scaler) -> pd.DataFrame:
    """Apply an ALREADY-FIT scaler (from fit_transform_columns) to new data."""
    out = df.copy()
    out[columns] = scaler.transform(out[columns])
    return out
