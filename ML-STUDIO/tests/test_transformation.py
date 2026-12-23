"""
tests/test_transformation.py

Tests for src/preprocessing/transformation.py: scaler selection and the
fit/transform split (fitting must only ever happen once, explicitly).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.transformation import (
    fit_transform_columns,
    get_scaler,
    transform_columns,
)


def _make_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Quantity": [1, 2, 3, 4, 100],
            "Price": [5.0, 5.5, 6.0, 6.5, 500.0],
        }
    )


def test_get_scaler_unknown_method_raises():
    with pytest.raises(ValueError):
        get_scaler("not_a_real_method")


@pytest.mark.parametrize("method", ["standard", "minmax", "robust"])
def test_fit_transform_columns_scales_values(method):
    df = _make_df()
    scaled, scaler = fit_transform_columns(df, ["Quantity", "Price"], method=method)
    assert scaled.shape == df.shape
    assert list(scaled.columns) == list(df.columns)
    # The scaler must have actually changed the values (unless degenerate).
    assert not scaled["Price"].equals(df["Price"])


def test_minmax_scaler_bounds_are_0_and_1():
    df = _make_df()
    scaled, _ = fit_transform_columns(df, ["Quantity"], method="minmax")
    assert scaled["Quantity"].min() == pytest.approx(0.0)
    assert scaled["Quantity"].max() == pytest.approx(1.0)


def test_standard_scaler_mean_is_approximately_zero():
    df = _make_df()
    scaled, _ = fit_transform_columns(df, ["Quantity"], method="standard")
    assert scaled["Quantity"].mean() == pytest.approx(0.0, abs=1e-9)


def test_transform_columns_reuses_fitted_scaler_without_refitting():
    """
    The whole point of splitting fit_transform / transform: a test set
    must be transformed using the TRAIN set's statistics, never its own.
    """
    train_df = pd.DataFrame({"Price": [1.0, 2.0, 3.0, 4.0, 5.0]})
    test_df = pd.DataFrame({"Price": [100.0, 200.0]})  # wildly different scale

    _, scaler = fit_transform_columns(train_df, ["Price"], method="standard")
    transformed_test = transform_columns(test_df, ["Price"], scaler)

    # Because the scaler was fit on train (mean=3, std~1.41), these test
    # values must come out as large positive numbers, not re-centered
    # around the test set's own mean.
    assert transformed_test["Price"].iloc[0] > 10


def test_fit_transform_does_not_mutate_original_dataframe():
    df = _make_df()
    original = df.copy()
    fit_transform_columns(df, ["Quantity"], method="robust")
    pd.testing.assert_frame_equal(df, original)
