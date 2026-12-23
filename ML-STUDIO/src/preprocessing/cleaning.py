"""
src/preprocessing/cleaning.py

Turns the diagnostic counts from src/data/validator.py into actual,
CONFIGURABLE actions on the data — and nothing happens silently.

Design rules enforced here (from the project brief):
  - The original/raw DataFrame is never mutated in place; every function
    returns a NEW DataFrame.
  - Every action reports exactly how many rows it affected.
  - Cancellations (Invoice starting with "C") are identified and FLAGGED,
    never silently merged with "ordinary negative quantity" anomalies —
    a cancellation is a normal (if negative) business event; a negative
    quantity on a non-cancellation invoice is a data-quality problem.
  - Nothing is dropped unless the caller explicitly asks for it via the
    CleaningConfig flags below.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class CleaningConfig:
    """
    Explicit, auditable configuration for what `clean_dataset` will do.

    Every default is the SAFEST option (i.e. "don't delete anything") so
    that calling `clean_dataset(df)` with no arguments never surprises
    anyone — a user (or the Streamlit UI) has to opt into deletions.
    """
    drop_duplicate_rows: bool = False
    drop_rows_missing_customer_id: bool = False
    drop_invalid_quantity_rows: bool = False   # quantity <= 0 AND not a cancellation
    drop_invalid_price_rows: bool = False      # price <= 0
    drop_unparseable_dates: bool = False


@dataclass
class CleaningReport:
    """How many rows were affected by each step actually performed."""
    rows_before: int
    rows_after: int
    duplicates_removed: int = 0
    missing_customer_id_removed: int = 0
    invalid_quantity_removed: int = 0
    invalid_price_removed: int = 0
    unparseable_dates_removed: int = 0
    cancellations_flagged: int = 0
    invalid_quantity_flagged_not_removed: int = 0
    invalid_price_flagged_not_removed: int = 0


def flag_cancellations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add an `IsCancellation` boolean column.

    Business rule (matches UCI's own documentation of the dataset):
    an invoice number starting with "C" is a cancellation of a previous
    order. Its negative quantity is EXPECTED and meaningful — it is not
    a data error and must not be treated the same as an arbitrary
    negative-quantity anomaly on a normal invoice.
    """
    out = df.copy()
    out["IsCancellation"] = out["Invoice"].astype(str).str.startswith("C")
    return out


def flag_invalid_quantity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add an `IsInvalidQuantity` boolean column: True when Quantity <= 0
    on a row that is NOT a cancellation (those are flagged separately,
    see flag_cancellations). Requires `flag_cancellations` to have run
    first, or treats every non-positive quantity as invalid otherwise.
    """
    out = df.copy()
    quantity_numeric = pd.to_numeric(out["Quantity"], errors="coerce")
    is_cancellation = out["IsCancellation"] if "IsCancellation" in out.columns else False
    out["IsInvalidQuantity"] = (quantity_numeric <= 0) & (~is_cancellation)
    return out


def flag_invalid_price(df: pd.DataFrame) -> pd.DataFrame:
    """Add an `IsInvalidPrice` boolean column: True when Price <= 0."""
    out = df.copy()
    price_numeric = pd.to_numeric(out["Price"], errors="coerce")
    out["IsInvalidPrice"] = price_numeric <= 0
    return out


def detect_outliers_iqr(series: pd.Series, k: float = 1.5) -> pd.Series:
    """
    Classic IQR (interquartile range) outlier rule.

    A value is an outlier if it falls outside:
        [Q1 - k * IQR,  Q3 + k * IQR]
    where IQR = Q3 - Q1, Q1 = 25th percentile, Q3 = 75th percentile.

    k=1.5 is the conventional "mild outlier" threshold (same constant
    used to draw whiskers on a boxplot). Returns a boolean Series aligned
    with the input's index — it does not remove anything.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    q1 = numeric.quantile(0.25)
    q3 = numeric.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - k * iqr
    upper_bound = q3 + k * iqr
    return (numeric < lower_bound) | (numeric > upper_bound)


def detect_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """
    Z-score outlier rule: flags a value if it is more than `threshold`
    standard deviations away from the mean.

        z = (x - mean) / std

    Sensitive to the mean/std themselves being pulled by extreme values,
    which is precisely why we offer IQR as an alternative — on heavily
    skewed columns like Price, the two methods can disagree, and that
    disagreement is itself informative (shown side-by-side in the
    Data Explorer / notebook 03).
    """
    numeric = pd.to_numeric(series, errors="coerce")
    mean = numeric.mean()
    std = numeric.std(ddof=0)
    if std == 0 or pd.isna(std):
        return pd.Series(False, index=series.index)
    z_scores = (numeric - mean) / std
    return z_scores.abs() > threshold


def clean_dataset(
    df: pd.DataFrame,
    config: CleaningConfig | None = None,
) -> tuple[pd.DataFrame, CleaningReport]:
    """
    Apply the configured cleaning steps and return (cleaned_df, report).

    The input DataFrame is never modified in place — a fresh copy is
    returned. Flags (`IsCancellation`, `IsInvalidQuantity`,
    `IsInvalidPrice`) are ALWAYS added, regardless of config, because
    flagging is informational and never destructive. Actual row removal
    only happens for the specific `drop_*` flags the caller sets to True.
    """
    config = config or CleaningConfig()
    rows_before = len(df)

    working = flag_cancellations(df)
    working = flag_invalid_quantity(working)
    working = flag_invalid_price(working)

    report = CleaningReport(
        rows_before=rows_before,
        rows_after=rows_before,  # updated below as steps run
        cancellations_flagged=int(working["IsCancellation"].sum()),
        invalid_quantity_flagged_not_removed=int(working["IsInvalidQuantity"].sum()),
        invalid_price_flagged_not_removed=int(working["IsInvalidPrice"].sum()),
    )

    if config.drop_duplicate_rows:
        # Compare on original columns only, so the flags we just added
        # don't themselves prevent two truly-duplicate rows from matching.
        original_columns = [c for c in df.columns]
        duplicate_mask = working.duplicated(subset=original_columns)
        report.duplicates_removed = int(duplicate_mask.sum())
        working = working.loc[~duplicate_mask]

    if config.drop_rows_missing_customer_id:
        missing_mask = working["CustomerID"].isna()
        report.missing_customer_id_removed = int(missing_mask.sum())
        working = working.loc[~missing_mask]

    if config.drop_invalid_quantity_rows:
        report.invalid_quantity_removed = int(working["IsInvalidQuantity"].sum())
        working = working.loc[~working["IsInvalidQuantity"]]

    if config.drop_invalid_price_rows:
        report.invalid_price_removed = int(working["IsInvalidPrice"].sum())
        working = working.loc[~working["IsInvalidPrice"]]

    if config.drop_unparseable_dates:
        parsed = pd.to_datetime(working["InvoiceDate"], errors="coerce")
        unparseable_mask = parsed.isna() & working["InvoiceDate"].notna()
        report.unparseable_dates_removed = int(unparseable_mask.sum())
        working = working.loc[~unparseable_mask]

    working = working.reset_index(drop=True)
    report.rows_after = len(working)
    return working, report


def remove_duplicate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Standalone convenience: drop exact duplicate rows, return count removed."""
    duplicate_mask = df.duplicated()
    n_removed = int(duplicate_mask.sum())
    cleaned = df.loc[~duplicate_mask].reset_index(drop=True)
    return cleaned, n_removed
