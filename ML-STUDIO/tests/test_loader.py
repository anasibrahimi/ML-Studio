"""
tests/test_loader.py

Tests for src/data/loader.py.

We don't have the real 45 MB UCI file in version control (and shouldn't —
see .gitignore), so these tests focus on:
    1. The synthetic sample loader (load_sample), which needs no file.
    2. CSV loading, using a small CSV we write to a temp file in the test.
    3. Error handling for bad inputs.
"""

from __future__ import annotations

import io

import pandas as pd
import pytest

from src.data.loader import (
    CLEAN_COLUMNS,
    DatasetLoadError,
    load_csv,
    load_dataset,
    load_sample,
)


def test_load_sample_has_expected_columns():
    result = load_sample()
    assert list(result.dataframe.columns) == CLEAN_COLUMNS


def test_load_sample_is_marked_synthetic():
    result = load_sample()
    assert result.is_synthetic is True
    assert result.source_type == "sample"


def test_load_sample_is_reproducible():
    """Same random_state must give the exact same data every time."""
    first = load_sample(random_state=42)
    second = load_sample(random_state=42)
    pd.testing.assert_frame_equal(first.dataframe, second.dataframe)


def test_load_sample_different_seed_differs():
    first = load_sample(random_state=1)
    second = load_sample(random_state=2)
    assert not first.dataframe.equals(second.dataframe)


def test_load_sample_has_some_cancellations():
    """Cancellation invoices (prefixed 'C') should exist, by construction."""
    result = load_sample(n_customers=200, random_state=7)
    invoices = result.dataframe["Invoice"].astype(str)
    assert invoices.str.startswith("C").any()


def test_load_sample_not_empty():
    result = load_sample(n_customers=10)
    assert len(result.dataframe) > 0


def test_load_csv_renames_customer_id_column():
    csv_text = (
        "Invoice,StockCode,Description,Quantity,InvoiceDate,Price,Customer ID,Country\n"
        "536365,85123A,WHITE HANGING HEART T-LIGHT HOLDER,6,2010-12-01 08:26:00,2.55,17850.0,United Kingdom\n"
    )
    buffer = io.StringIO(csv_text)
    result = load_csv(buffer)
    assert "CustomerID" in result.dataframe.columns
    assert "Customer ID" not in result.dataframe.columns
    assert len(result.dataframe) == 1


def test_load_csv_invalid_content_raises_dataset_load_error():
    # A binary blob is not valid CSV text and should raise our custom error,
    # not an unhandled pandas exception.
    buffer = io.BytesIO(b"\xff\xfe\x00\x01not,a,real,csv\xffmore garbage\x00\x01")
    with pytest.raises(DatasetLoadError):
        load_csv(buffer)


def test_load_dataset_dispatches_to_sample():
    result = load_dataset(source=None, source_type="sample")
    assert result.source_type == "sample"


def test_load_dataset_unknown_type_raises():
    with pytest.raises(DatasetLoadError):
        load_dataset(source=None, source_type="parquet")
