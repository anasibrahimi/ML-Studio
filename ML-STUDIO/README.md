# ML Studio V1

An end-to-end, modular Machine Learning platform built with Python and
Streamlit, using the **UCI Online Retail II** dataset as a running example.

This is an **educational engineering project**. The goal is not just to
produce predictions, but to practice and demonstrate the complete ML
lifecycle: data loading → validation → cleaning → feature engineering →
modeling (regression, classification, clustering) → evaluation →
deployment in an interactive app.

> **Status: Phase 1 complete.** Dataset loading and validation are
> implemented and tested. Preprocessing, feature engineering, modeling,
> and the Streamlit interface are **not implemented yet** — they arrive in
> later phases (see [Roadmap](#roadmap)).

## 1. Objectives

- Understand and implement, from scratch, the full ML lifecycle on a real,
  messy, transactional dataset.
- Build customer-level features (RFM and beyond) from raw invoice lines.
- Train and honestly compare regression, classification, and clustering
  models — with correct temporal validation, no data leakage, and no
  fabricated results.
- Ship the result as a usable, well-organized Streamlit application.

## 2. Dataset

**UCI Online Retail II**
Source: <https://archive.ics.uci.edu/dataset/502/online+retail+ii>

- ~1,067,371 transactions across two years (Dec 2009 – Dec 2011).
- 8 original columns: `Invoice`, `StockCode`, `Description`, `Quantity`,
  `InvoiceDate`, `Price`, `Customer ID`, `Country`.
- Real-world data quality issues: missing customer IDs, cancelled orders
  (negative quantities), free-text product descriptions, etc.

The app supports three ways to get data in:

1. **Official Excel file** (`.xlsx`, as distributed by UCI).
2. **CSV upload** (same columns).
3. **Synthetic sample dataset**, generated on the fly for quick testing.
   This is **not real UCI data** — it is clearly labeled as synthetic
   everywhere it appears in the app, per this project's rule that we never
   claim data was downloaded unless the operation actually succeeded.

The official dataset itself is **not included in this repository** (see
`.gitignore`) — download it yourself from the link above and place it
under `data/raw/`, or upload it through the app.

## 3. Technologies

| Purpose              | Library        |
|-----------------------|---------------|
| Data handling          | pandas, numpy |
| Machine learning       | scikit-learn  |
| Static plotting        | matplotlib, seaborn |
| Interactive plotting   | plotly        |
| Web app                | streamlit     |
| Model persistence      | joblib        |
| Excel I/O              | openpyxl      |
| Testing                | pytest        |

MLflow is deliberately **not** a dependency in V1; it is listed as a
possible future extension (see [Roadmap](#roadmap)).

## 4. Architecture

```
ML-STUDIO/
├── data/
│   ├── raw/            # untouched source files (gitignored)
│   ├── processed/      # cleaned / feature-engineered outputs (gitignored)
│   └── sample/
├── notebooks/           # exploratory notebooks (added from Phase 3 onward)
├── src/
│   ├── data/
│   │   ├── loader.py        # reads Excel/CSV/sample -> DataFrame
│   │   └── validator.py     # checks schema + reports data quality
│   ├── preprocessing/        # (Phase 2)
│   ├── features/              # (Phase 3)
│   ├── models/                 # (Phases 4-6)
│   ├── evaluation/             # (Phases 4-6)
│   └── utils/
├── app/
│   ├── Home.py                # (Phase 7)
│   ├── components/
│   └── pages/
├── models/              # saved .joblib artifacts (gitignored)
├── tests/
│   ├── test_loader.py
│   └── test_validator.py
├── requirements.txt
├── pytest.ini
├── README.md
└── .gitignore
```

**Why this separation matters:**

- `src/data/loader.py` only reads files into a DataFrame and standardizes
  column names. It never drops or modifies a value.
- `src/data/validator.py` only *reports* on a DataFrame (missing columns,
  missing values, negative quantities, duplicates, etc.). It never drops
  or modifies a value either.
- Actually *fixing* anything (removing duplicates, handling cancellations,
  scaling features...) will live in `src/preprocessing/`, starting in
  Phase 2 — kept separate so the "what's wrong" report and the "what we
  did about it" log are always independently inspectable.
- `src/` contains no Streamlit code, and `app/` contains no modeling logic.
  The Streamlit pages will only call functions from `src/`.

## 5. Installation

Requires Python 3.12+.

```bash
# from the ML-STUDIO/ directory
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 6. Running the tests (Phase 1)

```bash
pytest -v
```

Expected: **20 passed**, covering:

- `tests/test_loader.py` — synthetic sample generation (shape, columns,
  reproducibility, presence of cancellations), CSV loading and column
  renaming, and error handling for bad input.
- `tests/test_validator.py` — schema validation (missing/extra columns,
  dtype warnings) and data-quality counts (duplicates, negative
  quantities/prices, cancelled invoices, missing customer IDs, date
  range), including edge cases (empty DataFrame, all customer IDs
  missing).

## 7. Running the loader/validator manually (no Streamlit yet)

```bash
python3 -c "
from src.data.loader import load_sample
from src.data.validator import validate_schema, generate_quality_report

result = load_sample(n_customers=80, random_state=42)
print(result.source_name, result.dataframe.shape)

schema = validate_schema(result.dataframe)
print('Schema valid:', schema.is_valid)

report = generate_quality_report(result.dataframe)
print('Rows:', report.n_rows, '| Unique customers:', report.n_unique_customers)
"
```

To load the **real** dataset instead, once you've downloaded it:

```python
from src.data.loader import load_excel
result = load_excel("data/raw/online_retail_II.xlsx")
```

## 8. ML Methodology (summary — detailed in later phases)

- **Regression**: predict a customer's future spending (`Future_Revenue`)
  using features built strictly from a historical observation window,
  with a temporal (not random) train/test split.
- **Classification**: predict `Will_Purchase` (1 if the customer buys
  again within the next 30 days), also temporally split, with explicit
  attention to class imbalance.
- **Clustering**: unsupervised customer segmentation on RFM features
  (Recency, Frequency, Monetary), evaluated with Silhouette, Davies-
  Bouldin, and Calinski-Harabasz indices — no supervised target is forced
  onto it.

## 9. Evaluation Methodology (summary)

- Regression: MAE, MSE, RMSE, R², residual analysis, feature importance.
- Classification: Accuracy, Precision, Recall, F1, ROC-AUC, confusion
  matrix, classification report.
- Clustering: Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz
  Index, PCA visualization, cluster profiling.
- All temporal experiments define, explicitly: historical observation
  window, prediction date, future target window, and eligible customer
  population. No random splitting is used for future-prediction tasks.

## 10. Known Limitations (Phase 1)

- Only the loader and validator exist so far — no cleaning, no feature
  engineering, no models, no UI yet.
- The synthetic sample dataset is for development/testing speed only; it
  does not reproduce the real dataset's statistical properties (it exists
  purely to exercise the code path, not to draw conclusions from).
- `load_excel()` has not yet been run against the real, official UCI file
  in this environment (no internet access to the UCI archive from here) —
  it has been exercised against the dtype/shape contract the sample data
  shares with it. You should confirm it against the real file on your own
  machine before trusting results from it, and tell me if anything differs
  so we can adjust the loader.

## 11. Roadmap

- **Phase 2**: Data Explorer page logic + preprocessing (cleaning,
  outliers, scaling) + tests.
- **Phase 3**: Customer-level feature engineering (RFM + more) + temporal
  modeling dataset.
- **Phase 4**: Regression models + evaluation.
- **Phase 5**: Classification models + evaluation.
- **Phase 6**: Clustering models + evaluation.
- **Phase 7**: Full Streamlit integration (all 7 pages + Home dashboard).
- **Phase 8**: End-to-end testing, bug fixing, documentation polish.
- **Future (post-V1)**: optional MLflow experiment tracking.

## Screenshots

_(placeholders — added once the Streamlit app exists, from Phase 7 onward)_

- `docs/screenshots/home.png`
- `docs/screenshots/data_explorer.png`
- `docs/screenshots/regression.png`
- `docs/screenshots/classification.png`
- `docs/screenshots/clustering.png`
