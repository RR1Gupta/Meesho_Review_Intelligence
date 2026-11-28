# Meesho Review Intelligence

An NLP and data-analysis project that studies Google Play reviews of the Meesho shopping app. It explores rating and review trends, identifies common complaint themes, predicts review sentiment, and presents the results in an interactive Streamlit dashboard.

[![Tests](https://github.com/RR1Gupta/Meesho_Review_Intelligence/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/RR1Gupta/Meesho_Review_Intelligence/actions/workflows/tests.yml)

**Live dashboard:** https://meeshoreviewintelligence.streamlit.app/  
**Source code:** https://github.com/RR1Gupta/Meesho_Review_Intelligence

> **Demo note:** The deployed app currently uses a sample of approximately 5,995 reviews. Dashboard metrics therefore describe the demo sample and may differ from analysis performed on the full dataset.

## Quick links

- [Explore the live dashboard](https://meeshoreviewintelligence.streamlit.app/)
- [Project overview](doc/PROJECT_OVERVIEW.md)
- [Dataset notes and limitations](doc/DATASET_NOTES.md)
- [Model card and evaluation details](doc/MODEL_CARD.md)
- [Exploratory and model-development notebook](Meesho_Review_Intelligence.ipynb)

## Dashboard

The Streamlit app includes seven sections:

- **Overview** — headline review and rating metrics.
- **Trends** — rating and review patterns over time.
- **Complaints** — common complaint categories and example reviews.
- **Sentiment Predictor** — predicts whether review text is positive or negative, with feature-based explanation.
- **Replies** — explores company replies and response patterns.
- **Model Card** — model evaluation metrics and cross-validation results.
- **Data** — dataset and sample information.

## Screenshots

The screenshots below show the dashboard's main sections. Open the [live dashboard](https://meeshoreviewintelligence.streamlit.app/) to interact with the filters and charts.

| Overview | Trends |
|---|---|
| ![Dashboard overview](doc/01-overview.png) | ![Review trends](doc/02-trends.png) |

| Complaint analysis | Sentiment predictor |
|---|---|
| ![Complaint themes](doc/03-complaints.png) | ![Sentiment prediction](doc/04-sentiment-predictor.png) |

| Prediction explanation | Replies analysis |
|---|---|
| ![Sentiment explanation](doc/05-sentiment-explanation.png) | ![Company replies](doc/06-replies.png) |

| Model card | Data preview |
|---|---|
| ![Model evaluation](doc/07-model-card.png) | ![Review data preview](doc/08-data-preview.png) |

## Project workflow

1. Load Google Play review data from CSV.
2. Validate fields, remove invalid and duplicate review text, and prepare dates and derived columns.
3. Explore ratings, review volumes, monthly/yearly trends, and company replies.
4. Categorise negative reviews using a transparent keyword-based complaint taxonomy.
5. Discover exploratory text topics using TF-IDF and Non-negative Matrix Factorization (NMF).
6. Train and evaluate a TF-IDF-based binary sentiment classifier.
7. Present the analysis through an interactive Streamlit dashboard.

## Project highlights

- Review-data cleaning and validation.
- Rating, review-volume, and time-based analysis.
- Rule-based complaint categorisation, supported by topic discovery.
- TF-IDF-based binary sentiment classification.
- Model evaluation using cross-validation, a held-out test set, and a time-based evaluation.
- Prediction explanations based on weighted TF-IDF features.
- Interactive visualisation with Streamlit and Plotly.
- Automated tests with pytest and GitHub Actions.

## Dataset and usage notice

The analysis was developed using a CSV named `Meesho.csv`, described in the project as containing approximately 36,000 Google Play reviews. The original dataset source URL and redistribution licence have **not yet been verified**.

This repository contains `data/sample_reviews.csv`, used by the deployed demo. The full original `Meesho.csv` is not included. Because the original source and licence have not been confirmed, do not assume that the dataset is licensed for reuse, redistribution, or commercial use. Confirm the source and licence before redistributing the full dataset.

Review data is user-generated app feedback. This project does not contain Meesho sales, orders, customer account records, or live company data. See [dataset notes](doc/DATASET_NOTES.md) for further details.

## Model evaluation

The recorded full-dataset experiment is summarised below. The full metrics are available in [reports/metrics.json](reports/metrics.json), with interpretation and limitations in the [model card](doc/MODEL_CARD.md).

| Evaluation | Macro-F1 |
|---|---:|
| Majority-class baseline (held-out test) | 0.400 |
| Complement Naive Bayes (cross-validation) | 0.935 |
| Linear SVM (cross-validation) | 0.950 |
| Tuned Logistic Regression (cross-validation) | 0.948 |
| Tuned Logistic Regression (held-out test) | **0.954** |
| Time-based test (2024 onward) | **0.949** |

The held-out test accuracy was **95.87%** and ROC-AUC was **0.988** in the recorded full-dataset experiment.

**Important interpretation:** sentiment labels are derived from star ratings (4–5 stars as positive and 1–2 stars as negative; 3-star reviews are excluded). A strong score indicates that review text aligns with the rating-derived labels; it does not prove that the model measures a reviewer's true satisfaction.

## Technology stack

- Python
- pandas and NumPy
- scikit-learn
- Streamlit
- Plotly
- pytest
- GitHub Actions
- Docker

## Run locally

1. Clone the repository:

   ```bash
   git clone https://github.com/RR1Gupta/Meesho_Review_Intelligence.git
   cd Meesho_Review_Intelligence
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the automated tests:

   ```bash
   python -m pytest -q
   ```

4. Start the dashboard:

   ```bash
   streamlit run app.py
   ```

The app uses `data/Meesho.csv` when that file is available locally; otherwise, it falls back to `data/sample_reviews.csv` for demo mode.

## Run with Docker

Build the image:

```bash
docker build -t meesho-review-intelligence .
```

Run the container:

```bash
docker run -p 8501:8501 meesho-review-intelligence
```

Then open http://localhost:8501 in your browser.

## Repository structure

```text
app.py
Meesho_Review_Intelligence.ipynb
analytics/
  sentiment_model.py
  topics.py
  trends.py
conftest.py
data/
  README.md
  sample_reviews.csv
doc/
  DATASET_NOTES.md
  MODEL_CARD.md
  PROJECT_OVERVIEW.md
  dashboard screenshots
models/
  README.md
  sentiment_model.joblib
reports/
  metrics.json
  topics.json
tests/
  test_project.py
utils/
  preprocess.py
.github/
  workflows/
    tests.yml
Dockerfile
requirements.txt
README.md
```

## Limitations

- Complaint categories use a keyword-based taxonomy and may include imperfect matches.
- Topic discovery is exploratory and should not be treated as verified ground truth.
- Reviews may contain Hinglish, spelling variations, sarcasm, or ambiguous wording.
- Results depend on the dataset sample and collection method.
- Historical review trends do not necessarily represent current customer experience.
- Model labels are derived from star ratings, so evaluation is not an independent human-sentiment assessment.
- This is an independent educational analysis and is not affiliated with or endorsed by Meesho.

## Author

**Riya Gupta**  
GitHub: [RR1Gupta](https://github.com/RR1Gupta)
