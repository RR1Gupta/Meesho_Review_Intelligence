# Dataset files

This folder contains the small demo dataset used by the deployed Streamlit dashboard:

- `sample_reviews.csv` — demo sample (approximately 5,995 rows).

The app looks for `data/Meesho.csv` first. If that full dataset is not present, it falls back to `data/sample_reviews.csv`.

The original full dataset (`Meesho.csv`, described in the notebook as approximately 36,000 rows) is not included in this public repository. Its original source URL and redistribution licence have not been verified, so it should not be uploaded or redistributed until permission and licence terms are confirmed.

See [dataset notes](../doc/DATASET_NOTES.md) for scope and interpretation details.
