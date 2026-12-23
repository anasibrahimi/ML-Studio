# Notebooks

Run in order. Each notebook is a working companion to the code in `src/`
— notebooks explore and explain; `src/` holds the reusable, tested logic
they call into. Notebooks never contain modeling logic that isn't also in
`src/` (the project architecture is meant to stay that way through every
phase).

| # | Notebook | Phase | Status |
|---|----------|-------|--------|
| 01 | `01_data_loading_understanding.ipynb` | 1 | ✅ Implemented |
| 02 | `02_exploratory_data_analysis.ipynb` | 2 | ✅ Implemented |
| 03 | `03_data_quality_cleaning.ipynb` | 2 | ✅ Implemented |
| 04 | `04_data_preprocessing.ipynb` | 2 | ✅ Implemented |
| 05 | `05_feature_engineering.ipynb` | 3 | 🔲 Planned |
| 06 | `06_rfm_customer_analysis.ipynb` | 3 | 🔲 Planned |
| 07 | `07_supervised_dataset_preparation.ipynb` | 3→4/5 bridge | 🔲 Planned |
| 08 | `08_regression_experiments.ipynb` | 4 | 🔲 Planned |
| 09 | `09_classification_experiments.ipynb` | 5 | 🔲 Planned |
| 10 | `10_clustering_experiments.ipynb` | 6 | 🔲 Planned |
| 11 | `11_model_interpretation.ipynb` | cross-cutting | 🔲 Planned |
| 12 | `12_model_comparison_tuning.ipynb` | cross-cutting / Module 8 | 🔲 Planned |

## Why 01–04 are real and 05–12 are outlines only

This project is built one approved phase at a time, and results are never
fabricated. Notebooks 01–04 only use code that already exists and is
tested (`src/data/`, `src/preprocessing/`) — they were executed
end-to-end and their outputs (tables, charts, counts) are real, computed
from the synthetic sample dataset.

Notebooks 05–12 call into feature-engineering and modeling code
(`src/features/`, `src/models/`, `src/evaluation/`) that **doesn't exist
yet**. Rather than inventing plausible-looking numbers for them, each one
is a structured outline: objective, planned sections, and exactly which
`src/` modules it's waiting on. They'll be filled in with real,
executable code as each phase is implemented and approved — and each will
be re-run end-to-end at that point, the same way 01–04 were.

## A note on the data

All four implemented notebooks run against `load_sample()` — a small
**synthetic** stand-in with the same 8 columns and the same basic quirks
as the real dataset (cancellations, missing customer IDs, a UK-heavy
country mix), used only because the real ~45 MB official UCI file isn't
available in the environment these were built in. Every one of them says
so explicitly, and swapping in the real file is a one-line change
(`load_excel("data/raw/online_retail_II.xlsx")` instead of
`load_sample()`). No conclusion in 01–04 should be read as a finding about
real retail behavior until re-run on the real file.
