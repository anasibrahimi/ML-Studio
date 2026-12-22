"""
src/data/validator.py

Responsible for checking that a loaded DataFrame actually looks like the
Online Retail II dataset, and for reporting data-quality issues.

This module ONLY reports — it never modifies or drops rows. Fixing issues
(removing duplicates, handling negative quantities, etc.) happens in
src/preprocessing/cleaning.py, on purpose, so that the "what is wrong with
this data" report and the "what did we do about it" log stay separate and
both stay visible to the user, as the project brief requires
("Make cleaning operations transparent").
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.data.loader import CLEAN_COLUMNS, EXPECTED_DTYPE_FAMILY

# Columns that MUST be present for the rest of the pipeline to work at all.
REQUIRED_COLUMNS = CLEAN_COLUMNS


@dataclass
class SchemaValidationResult:
    """Result of checking column names/types, before looking at the values."""
    is_valid: bool
    missing_columns: list[str] = field(default_factory=list)
    extra_columns: list[str] = field(default_factory=list)
    dtype_warnings: list[str] = field(default_factory=list)


@dataclass
class DataQualityReport:
    """
    Result of inspecting the VALUES in a schema-valid DataFrame.

    Every count here is informational. Nothing in this class causes rows
    to be dropped — a human (or a later, explicit preprocessing step)
    decides what to do with these numbers.
    """
    n_rows: int
    n_columns: int
    n_duplicate_rows: int
    missing_values_per_column: dict[str, int]
    n_missing_customer_id: int
    n_negative_quantity: int
    n_zero_quantity: int
    n_negative_or_zero_price: int
    n_cancelled_invoices: int          # Invoice starts with "C"
    n_unparseable_dates: int
    date_min: pd.Timestamp | None
    date_max: pd.Timestamp | None
    n_unique_customers: int
    n_unique_products: int
    n_unique_countries: int
    n_unique_invoices: int


def validate_schema(df: pd.DataFrame) -> SchemaValidationResult:
    """
    Check that all required columns are present.

    This is deliberately strict about MISSING columns (the app cannot work
    without them) but only WARNS about extra columns (a user's CSV export
    might legitimately carry extra fields we simply ignore).
    """
    present = set(df.columns)
    required = set(REQUIRED_COLUMNS)

    missing = sorted(required - present)
    extra = sorted(present - required)

    dtype_warnings = []
    for column, family in EXPECTED_DTYPE_FAMILY.items():
        if column not in df.columns:
            continue
        if family == "numeric" and not pd.api.types.is_numeric_dtype(df[column]):
            dtype_warnings.append(
                f"Column '{column}' is expected to be numeric but has dtype "
                f"'{df[column].dtype}'. It may contain non-numeric text."
            )

    return SchemaValidationResult(
        is_valid=(len(missing) == 0),
        missing_columns=missing,
        extra_columns=extra,
        dtype_warnings=dtype_warnings,
    )


def _safe_parse_dates(series: pd.Series) -> pd.Series:
    """Parse InvoiceDate without raising; unparseable values become NaT."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    return pd.to_datetime(series, errors="coerce")


def generate_quality_report(df: pd.DataFrame) -> DataQualityReport:
    """
    Build a DataQualityReport for a schema-valid DataFrame.

    Call validate_schema() first and check `is_valid` before calling this —
    it assumes every REQUIRED_COLUMNS entry exists.
    """
    missing_per_column = {col: int(df[col].isna().sum()) for col in df.columns}

    parsed_dates = _safe_parse_dates(df["InvoiceDate"])
    n_unparseable_dates = int(parsed_dates.isna().sum() - df["InvoiceDate"].isna().sum())
    n_unparseable_dates = max(n_unparseable_dates, 0)

    quantity_numeric = pd.to_numeric(df["Quantity"], errors="coerce")
    price_numeric = pd.to_numeric(df["Price"], errors="coerce")

    invoice_str = df["Invoice"].astype(str)

    return DataQualityReport(
        n_rows=len(df),
        n_columns=df.shape[1],
        n_duplicate_rows=int(df.duplicated().sum()),
        missing_values_per_column=missing_per_column,
        n_missing_customer_id=int(df["CustomerID"].isna().sum()),
        n_negative_quantity=int((quantity_numeric < 0).sum()),
        n_zero_quantity=int((quantity_numeric == 0).sum()),
        n_negative_or_zero_price=int((price_numeric <= 0).sum()),
        n_cancelled_invoices=int(invoice_str.str.startswith("C").sum()),
        n_unparseable_dates=n_unparseable_dates,
        date_min=parsed_dates.min() if parsed_dates.notna().any() else None,
        date_max=parsed_dates.max() if parsed_dates.notna().any() else None,
        n_unique_customers=int(df["CustomerID"].nunique(dropna=True)),
        n_unique_products=int(df["StockCode"].nunique(dropna=True)),
        n_unique_countries=int(df["Country"].nunique(dropna=True)),
        n_unique_invoices=int(df["Invoice"].nunique(dropna=True)),
    )
