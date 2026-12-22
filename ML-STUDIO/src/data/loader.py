"""
src/data/loader.py

Responsible for ONE thing: getting the Online Retail II data into a pandas
DataFrame with clean, consistent column names.

It does NOT clean the data (no removing duplicates, no handling negative
quantities, etc.) — that is the job of `src/preprocessing/cleaning.py`.
Keeping "loading" and "cleaning" separate is a deliberate architecture
choice: it lets us always go back to the untouched raw data if a cleaning
step turns out to be wrong.

Three supported sources, matching the project brief:
    1. load_excel()   -> the official UCI .xlsx file (two sheets, one per year)
    2. load_csv()     -> a user-uploaded CSV with the same columns
    3. load_sample()  -> a small SYNTHETIC dataset for quick testing

IMPORTANT: load_sample() does NOT download or copy real UCI data. It builds
a small fake dataset with the same shape/columns so the rest of the app can
be developed and tested without needing the 45 MB official file every time.
This is clearly labeled wherever it is used.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Column names, as they appear in the OFFICIAL UCI file, and the clean,
# code-friendly names we use everywhere else in the project.
# ---------------------------------------------------------------------------

RAW_TO_CLEAN_COLUMNS = {
    "Invoice": "Invoice",
    "StockCode": "StockCode",
    "Description": "Description",
    "Quantity": "Quantity",
    "InvoiceDate": "InvoiceDate",
    "Price": "Price",
    "Customer ID": "CustomerID",   # the only name that actually changes
    "Country": "Country",
}

# The column order we standardize to, after renaming.
CLEAN_COLUMNS = list(RAW_TO_CLEAN_COLUMNS.values())

# Expected pandas dtype "family" for each clean column.
# Used by the validator, not enforced here.
EXPECTED_DTYPE_FAMILY = {
    "Invoice": "string",
    "StockCode": "string",
    "Description": "string",
    "Quantity": "numeric",
    "InvoiceDate": "datetime",
    "Price": "numeric",
    "CustomerID": "numeric",   # UCI stores it as a float (has NaNs)
    "Country": "string",
}


class DatasetLoadError(Exception):
    """Raised when a dataset cannot be loaded or has an unusable structure."""


@dataclass
class LoadResult:
    """
    Wraps a loaded DataFrame with a bit of provenance metadata.

    We return this instead of a bare DataFrame so the UI (Streamlit) can
    always tell the user exactly what was loaded, from where, and whether
    it is real or synthetic data — per the project rule:
    "Never invent dataset values or claim that a dataset has been
    downloaded unless the operation succeeds."
    """
    dataframe: pd.DataFrame
    source_type: str              # "excel" | "csv" | "sample"
    source_name: str              # file name, or "synthetic sample"
    is_synthetic: bool = False
    sheets_loaded: list[str] = field(default_factory=list)


def _rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename raw UCI columns to our clean internal names, if present."""
    rename_map = {k: v for k, v in RAW_TO_CLEAN_COLUMNS.items() if k in df.columns}
    return df.rename(columns=rename_map)


def load_excel(
    file_path: Union[str, Path, io.BytesIO],
    sheet_names: Optional[list[str]] = None,
) -> LoadResult:
    """
    Load the official UCI "Online Retail II.xlsx" file.

    The official file ships as TWO sheets, one per year
    ("Year 2009-2010" and "Year 2010-2011"). We read every sheet found
    (unless `sheet_names` restricts it) and concatenate them into one
    DataFrame, tagging nothing extra — the InvoiceDate column already
    tells you which year a row belongs to.

    Raises
    ------
    DatasetLoadError
        If the file cannot be opened, or contains no readable sheets.
    """
    try:
        excel_file = pd.ExcelFile(file_path, engine="openpyxl")
    except Exception as exc:  # noqa: BLE001 - we want to re-raise as our own type
        raise DatasetLoadError(f"Could not open Excel file: {exc}") from exc

    sheets_to_read = sheet_names or excel_file.sheet_names
    if not sheets_to_read:
        raise DatasetLoadError("The Excel file has no sheets to read.")

    frames = []
    loaded_sheet_names = []
    for sheet in sheets_to_read:
        try:
            sheet_df = excel_file.parse(sheet)
        except Exception as exc:  # noqa: BLE001
            raise DatasetLoadError(f"Could not read sheet '{sheet}': {exc}") from exc
        sheet_df = _rename_columns(sheet_df)
        frames.append(sheet_df)
        loaded_sheet_names.append(sheet)

    combined = pd.concat(frames, ignore_index=True)

    source_name = (
        getattr(file_path, "name", None)
        or (Path(file_path).name if isinstance(file_path, (str, Path)) else "uploaded_file.xlsx")
    )

    return LoadResult(
        dataframe=combined,
        source_type="excel",
        source_name=str(source_name),
        is_synthetic=False,
        sheets_loaded=loaded_sheet_names,
    )


def load_csv(file_path: Union[str, Path, io.BytesIO]) -> LoadResult:
    """
    Load a user-uploaded CSV with the same columns as the official dataset.

    We do not assume the uploader used the exact raw column names, but we
    DO require that, after renaming, every expected column exists — that
    check happens in the validator, not here. This function's only job is
    "read the bytes into a DataFrame, standardize column names".
    """
    try:
        df = pd.read_csv(file_path)
    except Exception as exc:  # noqa: BLE001
        raise DatasetLoadError(f"Could not read CSV file: {exc}") from exc

    df = _rename_columns(df)

    source_name = (
        getattr(file_path, "name", None)
        or (Path(file_path).name if isinstance(file_path, (str, Path)) else "uploaded_file.csv")
    )

    return LoadResult(
        dataframe=df,
        source_type="csv",
        source_name=str(source_name),
        is_synthetic=False,
    )


def load_sample(
    n_customers: int = 60,
    avg_invoices_per_customer: int = 8,
    random_state: int = 42,
) -> LoadResult:
    """
    Build a small SYNTHETIC dataset with the same 8 columns as the official
    dataset, for fast local testing of the app without the real file.

    This is clearly NOT real Online Retail II data. Values (products,
    countries, prices) are plausible but fabricated. The random_state makes
    it reproducible: the same call always returns the same data, which
    matters for testing (see tests/test_loader.py).
    """
    rng = np.random.default_rng(random_state)

    countries = [
        "United Kingdom", "France", "Germany", "Spain", "Netherlands",
        "Portugal", "Belgium", "EIRE", "Switzerland", "Australia",
    ]
    # Country is NOT uniform in the real data (UK dominates) — we mimic that.
    country_weights = np.array([0.80, 0.03, 0.03, 0.02, 0.03, 0.02, 0.02, 0.02, 0.02, 0.01])

    products = [
        ("85123A", "WHITE HANGING HEART T-LIGHT HOLDER"),
        ("71053", "WHITE METAL LANTERN"),
        ("84406B", "CREAM CUPID HEARTS COAT HANGER"),
        ("22423", "REGENCY CAKESTAND 3 TIER"),
        ("21730", "GLASS STAR FROSTED T-LIGHT HOLDER"),
        ("22720", "SET OF 3 CAKE TINS PANTRY DESIGN"),
        ("20725", "LUNCH BAG RED RETROSPOT"),
        ("POST", "POSTAGE"),
    ]

    customer_ids = rng.integers(12000, 18000, size=n_customers)
    rows = []
    invoice_counter = 536365  # matches the real dataset's starting range

    start_date = pd.Timestamp("2010-01-01")
    end_date = pd.Timestamp("2011-12-09")
    date_span_days = (end_date - start_date).days

    for customer_id in customer_ids:
        n_invoices = max(1, rng.poisson(avg_invoices_per_customer))
        customer_country = rng.choice(countries, p=country_weights)

        for _ in range(n_invoices):
            invoice_counter += 1
            invoice_no = str(invoice_counter)
            # ~3% of invoices are cancellations, prefixed with "C" (as in real data)
            if rng.random() < 0.03:
                invoice_no = "C" + invoice_no

            invoice_date = start_date + pd.Timedelta(
                days=int(rng.integers(0, date_span_days)),
                hours=int(rng.integers(8, 19)),
                minutes=int(rng.integers(0, 60)),
            )
            n_lines = rng.integers(1, 6)
            for _ in range(n_lines):
                stock_code, description = products[rng.integers(0, len(products))]
                quantity = int(rng.integers(1, 25))
                price = round(float(rng.uniform(0.5, 40.0)), 2)

                if invoice_no.startswith("C"):
                    quantity = -quantity  # cancellations carry negative quantities

                rows.append(
                    {
                        "Invoice": invoice_no,
                        "StockCode": stock_code,
                        "Description": description,
                        "Quantity": quantity,
                        "InvoiceDate": invoice_date,
                        "Price": price,
                        "CustomerID": float(customer_id),
                        "Country": customer_country,
                    }
                )

    df = pd.DataFrame(rows, columns=CLEAN_COLUMNS)
    df = df.sort_values("InvoiceDate").reset_index(drop=True)

    return LoadResult(
        dataframe=df,
        source_type="sample",
        source_name="synthetic sample (not real UCI data)",
        is_synthetic=True,
    )


def load_dataset(
    source: Union[str, Path, io.BytesIO],
    source_type: str,
) -> LoadResult:
    """
    Single entry point the Streamlit app calls, so pages don't need to know
    about load_excel/load_csv/load_sample individually.

    Parameters
    ----------
    source : path or file-like object (ignored for "sample")
    source_type : one of "excel", "csv", "sample"
    """
    if source_type == "excel":
        return load_excel(source)
    if source_type == "csv":
        return load_csv(source)
    if source_type == "sample":
        return load_sample()
    raise DatasetLoadError(
        f"Unknown source_type '{source_type}'. Expected 'excel', 'csv', or 'sample'."
    )
