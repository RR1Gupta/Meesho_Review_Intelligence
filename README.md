# Meesho Review Intelligence

NLP analysis of ~36k Google Play reviews of the **Meesho shopping app**: complaint themes, rating trends, a sentiment classifier, and an interactive Streamlit dashboard.

**Live demo:** _add your Streamlit Community Cloud link here_

![Overview](docs/overview.png)
![Complaints](docs/complaints.png)
![Sentiment predictor](docs/predictor.png)

## What this project does

1. **Cleans** raw review data (validation, timestamp conversion, duplicate-text removal, reply-latency features).
2. **Explores** ratings, review length and trends over time (2018-2024).
3. **Finds what unhappy users complain about** with a transparent keyword taxonomy, cross-checked by unsupervised topic discovery (NMF).
4. **Trains a sentiment classifier** (negative vs positive) with a baseline, cross-validation across four models, a held-out test set and a time-based check.
5. **Serves everything in a 7-tab Streamlit app**: Overview, Trends, Complaints, Sentiment Predictor (with word-level explanation), Replies, Model Card, Data.

## Dataset

- **Content:** 36,000 Google Play reviews of the Meesho app (2018-09-14 to 2024-08-12): review text, 1-5 star score, upvotes, timestamps and the company's reply.
- **Source:** _add where you got the file (link) and its licence here_.
- **Cleaning:** 0 invalid rows and 157 duplicate review texts removed, leaving 35,843 reviews.
- **In this repo:** `data/sample_reviews.csv`, a 6,000-review random sample, so the app works out of the box in demo mode. The full `Meesho.csv` is not included.
- This is **app-review data**, not product listings or sales data.

## Key findings (descriptive)

- 63.6% of reviews are negative (1-2 stars) and 31.9% positive (4-5 stars); mean rating is 2.34.
- The most common themes in negative reviews (keyword heuristic, a review can match several themes): **Refund & returns (59%)**, **Delivery & shipping (48%)**, **Customer support (37%)**.
- Share of negative reviews by year: 2018: 44%, 2019: 40%, 2020: 49%, 2021: 74%, 2022: 82%, 2023: 83%, 2024: 47%. The swing may partly reflect how the reviews were collected, so treat it as descriptive.
- The company replies to 96.9% of reviews, but the five most common reply templates make up 76% of all replies.

## Sentiment model

- **Task:** positive (4-5 stars) vs negative (1-2 stars) on 34,232 reviews. 3-star reviews are excluded because they are genuinely mixed.
- **Method:** TF-IDF (1-2 grams) fitted *inside* the pipeline, so cross-validation never leaks vocabulary. Stratified 80/20 split, 5-fold CV on the training part, evaluated with macro-F1 because the classes are imbalanced.
- **Cross-validated macro-F1:** majority-class baseline 0.400, Complement Naive Bayes 0.935, Linear SVM 0.950, Logistic Regression (tuned) 0.948. Logistic Regression is used in the app because it gives probabilities and interpretable word weights.
- **Hold-out result:** macro-F1 **0.954** (baseline 0.400), accuracy 0.959, ROC-AUC 0.988.
- **Time-based check:** trained on reviews before 2024, tested on 2024 reviews: macro-F1 **0.949**.
- **How to read the scores:** labels come from star ratings, so a high score shows the text mirrors the stars, not that true satisfaction is measured. The most confident mistakes are mostly sarcasm or star/text mismatches.

## Project structure

```
app.py                         Streamlit dashboard (7 tabs)
conftest.py                    lets pytest import the project packages
utils/preprocess.py            validation and cleaning
analytics/sentiment_model.py   training, CV, temporal check, explanations
analytics/topics.py            complaint taxonomy and NMF topics
analytics/trends.py            monthly/yearly trends, reply statistics
tests/test_project.py          10 unit tests (run in GitHub Actions)
models/sentiment_model.joblib  trained model
reports/                       metrics.json, topics.json
data/sample_reviews.csv        6,000-review demo sample
.github/workflows/tests.yml    CI: install dependencies and run tests
Dockerfile                     container for deployment
```

## Run locally

```bash
pip install -r requirements.txt
python -m pytest -q
streamlit run app.py
```

The app uses `data/Meesho.csv` if you add the full file; otherwise it runs in demo mode on `data/sample_reviews.csv`. If the saved model was trained with a different scikit-learn version, the app refits it automatically on first load.

## Run with Docker

```bash
docker build -t meesho-review-intelligence .
docker run -p 8501:8501 meesho-review-intelligence
```

## Limitations

- Complaint themes come from a keyword taxonomy, not hand-labelled data, so some matches are noisy.
- Reviews mix English and Hinglish; TF-IDF handles this approximately, and a multilingual transformer would likely do better.
- Trends depend on how the reviews were collected.
- Nothing here measures sales, demand, profit or live Meesho data.

## Tech stack

Python, pandas, scikit-learn, Plotly, Streamlit, pytest, GitHub Actions, Docker.
