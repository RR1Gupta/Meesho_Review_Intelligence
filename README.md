# Meesho Review Intelligence

An NLP project analysing approximately **36,000 Google Play reviews** of the Meesho shopping app. It explores review sentiment, complaint themes, rating trends, company replies and topic patterns through a Streamlit dashboard.

**Live demo:** Not deployed yet.

## Dataset and cleaning

- Source data: 36,000 app reviews dated 2018-09-14 to 2024-08-12.
- Removed 157 duplicate review texts; no invalid rows were removed.
- Final cleaned dataset: **35,843 reviews**.
- This is app-review data, not product listings, orders or sales data.
- The original project ZIP contains a 6,000-review demo sample. It is not included in this public repository until its redistribution licence/terms are confirmed. To run the app, place an authorised `sample_reviews.csv` or your own `Meesho.csv` inside `data/`.

## Key findings

- **63.6%** of reviews were negative (1-2 stars), **31.9%** positive (4-5 stars); average rating was **2.34/5**.
- Most frequent themes in negative reviews (keyword-based, multi-label): **Refund & returns 59%**, **Delivery & shipping 48%**, **Customer support 37%**.
- Negative-review share by year: 2018 **44%**, 2019 **40%**, 2020 **49%**, 2021 **74%**, 2022 **82%**, 2023 **83%**, 2024 **47%**. These are descriptive results and may be affected by review-collection methods.
- Company reply rate: **96.9%**. The five most common reply templates account for **76%** of replies.

## Sentiment model results

Task: classify positive (4-5 stars) versus negative (1-2 stars) reviews. Three-star reviews were excluded. The model used TF-IDF unigrams and bigrams, a stratified 80/20 train-test split and 5-fold cross-validation on the training set.

| Model | Cross-validation macro-F1 |
|---|---:|
| Majority-class baseline | 0.400 |
| Complement Naive Bayes | 0.935 |
| Linear SVM | 0.950 |
| Tuned Logistic Regression | 0.948 |

**Hold-out test results (tuned Logistic Regression):**
- Macro-F1: **0.954**
- Accuracy: **0.959**
- ROC-AUC: **0.988**
- Temporal test (trained before 2024-01-01, tested on newer reviews): macro-F1 **0.949**

The labels are derived from star ratings. These scores show how well review text predicts rating-derived sentiment; they do not prove that the model measures true customer satisfaction.

## Project structure

```
app.py                         Streamlit dashboard
utils/preprocess.py            Review validation and cleaning
analytics/sentiment_model.py   Sentiment model and explanations
analytics/topics.py            Complaint categories and NMF topics
analytics/trends.py            Rating trends and company-reply analytics
tests/                         Pytest tests
models/                        Saved sentiment model
reports/                       Model metrics and discovered topics
data/                           Add an authorised review CSV here
```

## Run locally

```bash
pip install -r requirements.txt
python -m pytest -q
streamlit run app.py
```

The app looks for `data/Meesho.csv` first, then `data/sample_reviews.csv`. Neither CSV is currently in this repository; add a dataset only after confirming its redistribution permission. The precomputed metrics and topic reports are included. The saved `models/sentiment_model.joblib` binary is still missing, so the app will train a model from the CSV you provide.

## Limitations

- Complaint categories are based on keyword patterns, not manually labelled ground truth; some matches may be noisy.
- Review text may include English and Hinglish. A multilingual transformer could improve language coverage.
- Trends depend on the source and method used to collect reviews.
- The project does not measure sales, demand, revenue or profit.
- Confirm the source dataset's licence and collection terms before redistributing review data.

## Tech stack

Python, Pandas, NumPy, scikit-learn, TF-IDF, NMF, Plotly, Streamlit, pytest and GitHub Actions.
