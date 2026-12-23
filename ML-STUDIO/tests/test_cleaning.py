"""
tests/test_cleaning.py

Tests for src/preprocessing/cleaning.py. Uses a small hand-built
DataFrame (shared pattern with test_validator.py) so every expected
count is known in advance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.cleaning import (
    CleaningConfig,
    clean_dataset,
    detect_outliers_iqr,
    detect_outliers_zscore,
    flag_cancellations,
    flag_invalid_price,
    flag_invalid_quantity,
    remove_duplicate_rows,
)


def _make_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Invoice": ["536365", "536365", "C536366", "536367", "536368"],
            "StockCode": ["85123A", "71053", "85123A", "22423", "22423"],
            "Description": ["A", "B", "A", "C", "C"],
            "Quantity": [6, 3, -6, 0, -2],   # last one: invalid, NOT a cancellation
            "InvoiceDate": pd.to_datetime(
                ["2010-01-01", "2010-01-01", "2010-01-02", "2010-01-03", "2010-01-03"]
            ),
            "Price": [2.55, 3.39, 2.55, -1.0, 5.0],
            "CustomerID": [17850.0, 17850.0, 17850.0, None, 18200.0],
            "Country": ["United Kingdom"] * 5,
        }
    )


def test_flag_cancellations_matches_invoice_prefix():
    df = flag_cancellations(_make_df())
    assert df["IsCancellation"].tolist() == [False, False, True, False, False]


def test_flag_invalid_quantity_excludes_cancellations():
    df = flag_cancellations(_make_df())
    df = flag_invalid_quantity(df)
    # row index 2 is a cancellation (negative qty but valid business event)
    # row index 3 (qty=0) and row index 4 (qty=-2) are invalid, non-cancellation
    assert df["IsInvalidQuantity"].tolist() == [False, False, False, True, True]


def test_flag_invalid_price():
    df = flag_invalid_price(_make_df())
    assert df["IsInvalidPrice"].tolist() == [False, False, False, True, False]


def test_detect_outliers_iqr_flags_extreme_value():
    series = pd.Series([10, 11, 12, 13, 14, 1000])
    mask = detect_outliers_iqr(series)
    assert mask.iloc[-1] == True  # noqa: E712 - explicit bool check reads clearer here
    assert mask.iloc[:-1].sum() == 0


def test_detect_outliers_zscore_flags_extreme_value():
    series = pd.Series([10, 11, 12, 13, 14, 1000])
    mask = detect_outliers_zscore(series, threshold=2.0)
    assert mask.iloc[-1] == True  # noqa: E712


def test_detect_outliers_zscore_handles_zero_std():
    series = pd.Series([5, 5, 5, 5])
    mask = detect_outliers_zscore(series)
    assert not mask.any()


def test_clean_dataset_default_config_removes_nothing():
    df = _make_df()
    cleaned, report = clean_dataset(df)
    assert report.rows_before == 5
    assert report.rows_after == 5  # nothing dropped by default
    assert "IsCancellation" in cleaned.columns
    assert "IsInvalidQuantity" in cleaned.columns
    assert "IsInvalidPrice" in cleaned.columns


def test_clean_dataset_can_drop_invalid_quantity_rows():
    df = _make_df()
    config = CleaningConfig(drop_invalid_quantity_rows=True)
    cleaned, report = clean_dataset(df, config)
    assert report.invalid_quantity_removed == 2
    assert report.rows_after == 3
    assert not cleaned["IsInvalidQuantity"].any()


def test_clean_dataset_can_drop_invalid_price_rows():
    df = _make_df()
    config = CleaningConfig(drop_invalid_price_rows=True)
    cleaned, report = clean_dataset(df, config)
    assert report.invalid_price_removed == 1
    assert report.rows_after == 4


def test_clean_dataset_can_drop_missing_customer_id():
    df = _make_df()
    config = CleaningConfig(drop_rows_missing_customer_id=True)
    cleaned, report = clean_dataset(df, config)
    assert report.missing_customer_id_removed == 1
    assert report.rows_after == 4


def test_clean_dataset_does_not_mutate_input():
    df = _make_df()
    original_columns = list(df.columns)
    clean_dataset(df, CleaningConfig(drop_invalid_quantity_rows=True))
    assert list(df.columns) == original_columns  # original untouched


def test_remove_duplicate_rows():
    df = _make_df()
    df_with_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    cleaned, n_removed = remove_duplicate_rows(df_with_dup)
    assert n_removed == 1
    assert len(cleaned) == 5


def test_clean_dataset_empty_dataframe_does_not_crash():
    df = _make_df().iloc[0:0]  # zero rows, same columns/dtypes
    cleaned, report = clean_dataset(df, CleaningConfig(drop_duplicate_rows=True))
    assert report.rows_before == 0
    assert report.rows_after == 0
