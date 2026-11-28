# Project overview

## Objective

Meesho Review Intelligence is an educational data-analysis and NLP project that explores user reviews of the Meesho shopping app. The goal is to turn review text and ratings into understandable summaries, complaint themes, sentiment predictions, and visual insights.

## Analysis workflow

1. **Load and prepare review data** — read the available CSV and prepare review fields for analysis.
2. **Explore review patterns** — examine ratings, review counts, and time-based trends.
3. **Explore complaint themes** — group review text into common complaint categories and use topic discovery as an exploratory aid.
4. **Classify sentiment** — use TF-IDF text features with machine-learning classifiers to predict positive or negative sentiment.
5. **Evaluate the model** — use cross-validation and a held-out test set to assess model performance.
6. **Present results** — display analysis and predictions through a Streamlit dashboard.

## Dashboard sections

- **Overview:** headline review and rating metrics.
- **Trends:** rating and review patterns over time.
- **Complaints:** common complaint categories and example reviews.
- **Sentiment Predictor:** sentiment prediction for entered review text.
- **Replies:** company-reply and response-pattern exploration.
- **Model Card:** evaluation metrics and cross-validation results.
- **Data:** information about the dataset and demo sample.

## Technology

Python, pandas, scikit-learn, Streamlit, Plotly, pytest, GitHub Actions, and Docker.

## Run locally

From the repository root:

```bash
pip install -r requirements.txt
python -m pytest -q
streamlit run app.py
```

For complete setup and Docker instructions, see the [main README](../README.md).

## Important interpretation

Sentiment labels are rating-derived: 4–5 star reviews are treated as positive, 1–2 star reviews as negative, and 3-star reviews are excluded. Therefore, model performance measures alignment with those rating-derived labels; it does not establish a reviewer's true emotional state or satisfaction.
