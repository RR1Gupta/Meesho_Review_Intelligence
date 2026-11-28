# Meesho Review Intelligence

An NLP and data-analysis project that studies Google Play reviews of the Meesho shopping app. It explores rating and review trends, identifies common complaint themes, predicts review sentiment, and presents the results in an interactive Streamlit dashboard.

**Live dashboard:** https://meeshoreviewintelligence.streamlit.app/  
**Source code:** https://github.com/RR1Gupta/Meesho_Review_Intelligence

> **Demo note:** The deployed app currently uses a sample of approximately 5,995 reviews. Dashboard metrics therefore describe the demo sample and may differ from analysis performed on the full dataset.

## Dashboard

The Streamlit app includes the following sections:

- **Overview** — headline review and rating metrics.
- **Trends** — rating and review patterns over time.
- **Complaints** — common complaint categories and example reviews.
- **Sentiment Predictor** — predicts whether review text is positive or negative.
- **Replies** — explores company replies and response patterns.
- **Model Card** — model evaluation metrics and cross-validation results.
- **Data** — dataset and sample information.

Open the [live dashboard](https://meeshoreviewintelligence.streamlit.app/) to explore the app.

## Screenshots

The screenshots below show the live dashboard's main sections. Open the [live dashboard](https://meeshoreviewintelligence.streamlit.app/) to interact with the filters and charts.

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

## Jupyter notebook

The exploratory and model-development notebook is available here: [Meesho Review Intelligence notebook](Meesho_Review_Intelligence.ipynb). It documents the original full-dataset workflow. The deployed dashboard uses the smaller demo CSV in `data/sample_reviews.csv`.

## Project highlights

- Review-data cleaning and validation.
- Rating, review-volume, and time-based analysis.
- Rule-based complaint categorisation, supported by topic discovery.
- TF-IDF-based binary sentiment classification.
- Model evaluation using cross-validation and a held-out test set.
- Interactive visualisation with Streamlit and Plotly.
- Automated tests with pytest and GitHub Actions.

## Dataset and usage notice

The analysis was developed using a CSV named `Meesho.csv`, described in the project as containing approximately 36,000 Google Play reviews. The original GitHub repository URL and the dataset's redistribution licence have **not yet been verified**.

This repository also contains `data/sample_reviews.csv`, used by the deployed demo. Because the original source and licence have not been confirmed, do not assume that the dataset is licensed for reuse, redistribution, or commercial use. If you are the dataset owner or know its original source, please provide the source URL and licence so this section can be corrected.

The full original `Meesho.csv` is not included. Review data is user-generated app feedback; this project does not contain Meesho sales, orders, customer account records, or live company data.

## Model evaluation

The project README's recorded evaluation reports:

| Evaluation | Macro-F1 |
|---|---:|
| Majority-class baseline | 0.400 |
| Complement Naive Bayes (cross-validation) | 0.935 |
| Linear SVM (cross-validation) | 0.950 |
| Tuned Logistic Regression (cross-validation) | 0.948 |
| Held-out test set | **0.954** |
| Time-based 2024 test | **0.949** |

These are previously recorded project evaluation results. Refer to the model artefacts and `reports/` files in the repository for the evaluation outputs available in the current commit.

**Important interpretation:** sentiment labels are derived from star ratings (4–5 stars as positive and 1–2 stars as negative; 3-star reviews are excluded). A strong score indicates that review text aligns with the rating-derived labels; it does not prove that the model measures a reviewer's true satisfaction.

## Technology stack

- Python
- pandas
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

3. Run the tests:

   ```bash
   python -m pytest -q
   ```

4. Start the dashboard:

   ```bash
   streamlit run app.py
   ```

The app is designed to use `data/Meesho.csv` when the full dataset is available and otherwise use `data/sample_reviews.csv` for demo mode.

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
  sample_reviews.csv
models/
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

The list above describes the intended key project files; check the repository tree for the complete current contents.

## Limitations

- Complaint categories use a keyword-based taxonomy and may include imperfect matches.
- Topic discovery is exploratory and should not be treated as verified ground truth.
- Reviews may contain Hinglish, spelling variations, sarcasm, or ambiguous wording.
- Results depend on the dataset sample and collection method.
- Historical review trends do not necessarily represent current customer experience.
- This project is an independent educational analysis and is not affiliated with or endorsed by Meesho.

## Author

**Riya Gupta**  
GitHub: [RR1Gupta](https://github.com/RR1Gupta)
