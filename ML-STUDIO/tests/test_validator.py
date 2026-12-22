"""
tests/test_validator.py

Tests for src/data/validator.py, covering:
    - Schema validation (missing/extra columns).
    - Data quality report correctness on a small, hand-built DataFrame
      where we know the right answer for every count.
    - Edge cases: empty dataset, all-missing customer IDs, duplicates.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.loader import CLEAN_COLUMNS, load_sample
from src.data.validator import (
    generate_quality_report,
    validate_schema,
)


def _make_minimal_valid_df() -> pd.DataFrame:
    """A tiny, hand-crafted DataFrame where every quality count is known."""
    return pd.DataFrame(
        {
            "Invoice": ["536365", "536365", "C536366", "536367", "536367"],
            "StockCode": ["85123A", "71053", "85123A", "22423", "22423"],
            "Description": ["ITEM A", "ITEM B", "ITEM A", "ITEM C", "ITEM C"],
            "Quantity": [6, 3, -6, 0, 2],
            "InvoiceDate": pd.to_datetime(
                [
                    "2010-12-01 08:26:00",
                    "2010-12-01 08:26:00",
                    "2010-12-01 09:00:00",
                    "2010-12-02 10:00:00",
                    "2010-12-02 10:00:00",
                ]
            ),
            "Price": [2.55, 3.39, 2.55, -1.0, 5.0],
            "CustomerID": [17850.0, 17850.0, 17850.0, None, 18200.0],
            "Country": ["United Kingdom"] * 5,
        }
    )


# --------------------------- Schema validation ---------------------------

def test_validate_schema_passes_for_complete_dataframe():
    df = _make_minimal_valid_df()
    result = validate_schema(df)
    assert result.is_valid is True
    assert result.missing_columns == []


def test_validate_schema_detects_missing_columns():
    df = _make_minimal_valid_df().drop(columns=["Country", "Price"])
    result = validate_schema(df)
    assert result.is_valid is False
    assert set(result.missing_columns) == {"Country", "Price"}


def test_validate_schema_reports_extra_columns_without_failing():
    df = _make_minimal_valid_df()
    df["ExtraColumn"] = "something"
    result = validate_schema(df)
    assert result.is_valid is True  # extra columns don't invalidate the schema
    assert "ExtraColumn" in result.extra_columns


def test_validate_schema_warns_on_non_numeric_quantity():
    df = _make_minimal_valid_df()
    df["Quantity"] = df["Quantity"].astype(str) + "x"  # corrupt to text
    result = validate_schema(df)
    assert any("Quantity" in w for w in result.dtype_warnings)


# --------------------------- Data quality report ---------------------------

def test_quality_report_counts_on_known_dataframe():
    df = _make_minimal_valid_df()
    report = generate_quality_report(df)

    assert report.n_rows == 5
    assert report.n_columns == 8
    assert report.n_negative_quantity == 1       # the -6
    assert report.n_zero_quantity == 1           # the 0
    assert report.n_negative_or_zero_price == 1  # the -1.0
    assert report.n_cancelled_invoices == 1      # "C536366"
    assert report.n_missing_customer_id == 1
    assert report.n_unique_invoices == 3
    assert report.n_unique_customers == 2
    assert report.n_unique_products == 3
    assert report.n_unique_countries == 1


def test_quality_report_detects_duplicate_rows():
    df = _make_minimal_valid_df()
    df_with_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    report = generate_quality_report(df_with_dup)
    assert report.n_duplicate_rows == 1


def test_quality_report_date_range():
    df = _make_minimal_valid_df()
    report = generate_quality_report(df)
    assert report.date_min == pd.Timestamp("2010-12-01 08:26:00")
    assert report.date_max == pd.Timestamp("2010-12-02 10:00:00")


# --------------------------- Edge cases ---------------------------

def test_empty_dataframe_quality_report_does_not_crash():
    empty_df = pd.DataFrame({col: [] for col in CLEAN_COLUMNS})
    # Cast to expected-ish dtypes so comparisons (e.g. < 0) don't error
    empty_df["Quantity"] = empty_df["Quantity"].astype(float)
    empty_df["Price"] = empty_df["Price"].astype(float)
    empty_df["CustomerID"] = empty_df["CustomerID"].astype(float)

    schema_result = validate_schema(empty_df)
    assert schema_result.is_valid is True

    report = generate_quality_report(empty_df)
    assert report.n_rows == 0
    assert report.date_min is None
    assert report.date_max is None


def test_all_missing_customer_ids():
    df = _make_minimal_valid_df()
    df["CustomerID"] = None
    report = generate_quality_report(df)
    assert report.n_missing_customer_id == len(df)
    assert report.n_unique_customers == 0


def test_quality_report_on_synthetic_sample_runs_end_to_end():
    """Sanity check: validator must work on the loader's own sample output."""
    result = load_sample(n_customers=25, random_state=123)
    schema_result = validate_schema(result.dataframe)
    assert schema_result.is_valid is True

    report = generate_quality_report(result.dataframe)
    assert report.n_rows == len(result.dataframe)
    assert report.n_unique_customers <= 25
