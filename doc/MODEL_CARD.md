# Model Card — Meesho Review Intelligence

## 1. Model summary

This project uses a scikit-learn text-classification pipeline to estimate whether a Meesho app review has a positive or negative rating-derived sentiment.

- **Model:** TF-IDF text features + Logistic Regression
- **Feature extraction:** unigrams and bigrams, sublinear term frequency, up to 60,000 features
- **Classifier:** Logistic Regression with balanced class weights and the `liblinear` solver
- **Selected regularisation parameter:** `C = 5.0`
- **Saved artefact:** `models/sentiment_model.joblib`
- **scikit-learn version recorded for the experiment:** 1.6.1

The application can train a compatible model at runtime if the saved model is missing or its recorded scikit-learn version does not match the runtime version.

## 2. Intended use

The model is intended for an educational demonstration of NLP-based review analysis, exploratory sentiment summaries, and interactive review-text predictions.

It is not intended to make decisions about individual customers, sellers, refunds, credit, employment, or other high-impact outcomes. It does not predict product quality, sales, or a reviewer's verified emotional state.

## 3. Data and label construction

The recorded full-dataset experiment used a CSV described in the project as containing approximately 36,000 Google Play reviews. After cleaning, 35,843 rows remained; 157 duplicate review texts were removed.

For supervised binary classification:

- 4- and 5-star reviews are labelled **positive**.
- 1- and 2-star reviews are labelled **negative**.
- 3-star reviews are excluded as neutral.
- The recorded experiment used 34,232 labelled reviews: 22,808 negative and 11,424 positive.
- A stratified 80/20 train/test split produced 27,385 training rows and 6,847 held-out test rows.

**Source limitation:** the original dataset source URL and redistribution licence have not yet been verified. The full original CSV is not included in this repository. The deployed dashboard uses a sample of approximately 5,995 reviews, so its live metrics and predictions may differ from the full-dataset experiment.

## 4. Evaluation

The values below are copied from the committed `reports/metrics.json` experiment record. They are recorded project results, not a fresh training run performed while preparing this document.

### Cross-validation comparison

| Model | Mean CV macro-F1 |
|---|---:|
| Majority-class baseline | 0.400 |
| Complement Naive Bayes | 0.935 |
| Linear SVM | 0.950 |
| Tuned Logistic Regression | 0.948 |

The training process used 5-fold stratified cross-validation to compare models and tune Logistic Regression.

### Held-out test results

| Metric | Result |
|---|---:|
| Accuracy | 0.9587 |
| Macro-F1 | 0.9536 |
| Negative-class F1 | 0.9689 |
| Positive-class F1 | 0.9383 |
| ROC-AUC | 0.9882 |

Confusion matrix, with rows as actual classes (negative, positive) and columns as predicted classes (negative, positive):

| | Predicted negative | Predicted positive |
|---|---:|---:|
| Actual negative | 4,413 | 149 |
| Actual positive | 134 | 2,151 |

### Time-based evaluation

The recorded temporal check trained on reviews before 2024-01-01 (19,112 rows) and evaluated on reviews from 2024-01-01 onward (15,120 rows).

| Metric | Result |
|---|---:|
| Accuracy | 0.9490 |
| Macro-F1 | 0.9490 |
| ROC-AUC | 0.9853 |

This time-based result is a useful additional check, but it does not guarantee performance on future reviews, other platforms, or a differently collected dataset.

## 5. Limitations and risks

- **Proxy labels:** labels come from star ratings, not independently annotated human sentiment. The model learns patterns associated with ratings.
- **Language variation:** Hinglish, regional expressions, spelling errors, sarcasm, code-switching, and context can reduce prediction quality.
- **Dataset uncertainty:** the original source and licence are unverified; the available sample may not represent all Meesho users or review periods.
- **Domain scope:** the model analyses app reviews, not product listings, transactions, seller performance, or company operations.
- **Interpretability:** TF-IDF feature contributions show which learned terms influenced a prediction; they do not establish causation or explain the reviewer's intent.
- **Distribution shift:** vocabulary, app changes, review practices, and user populations may change over time.

## 6. Responsible use

Treat predictions as estimates for exploration, not facts. Review the original text and context before drawing conclusions. Do not use the model to make decisions about people or to claim that it measures Meesho's current service quality.

## 7. Reproducibility and related files

- Training and evaluation implementation: `analytics/sentiment_model.py`
- Text cleaning: `utils/preprocess.py`
- Recorded evaluation output: `reports/metrics.json`
- Saved pipeline: `models/sentiment_model.joblib`
- Automated tests: `tests/test_project.py`
- Dataset scope and licence note: `DATASET_NOTES.md`
