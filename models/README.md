# Saved model

This folder contains:

- `sentiment_model.joblib` — the saved scikit-learn sentiment-classification pipeline used by the application when the model artefact is available.

The model predicts binary sentiment (positive or negative) from review text. Its training labels are derived from star ratings: 4–5 stars are positive, 1–2 stars are negative, and 3-star reviews are excluded.

The evaluation results recorded for the full-dataset experiment are in [reports/metrics.json](../reports/metrics.json). They measure agreement with rating-derived labels and should not be interpreted as proof of a reviewer's true sentiment.

If the saved model is unavailable or incompatible with the installed scikit-learn version, consult the app's model-loading/training logic before replacing it.
