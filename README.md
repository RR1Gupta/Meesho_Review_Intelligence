# Meesho Review Intelligence

NLP analysis of Google Play reviews of the Meesho shopping app, with complaint themes, rating trends, sentiment classification, and a Streamlit dashboard.

## Project status

The source code and report files are being added. The original ZIP also contains two binary assets (`data/sample_reviews.csv` and `models/sentiment_model.joblib`); those are not included in this text-file upload. Add them from the original ZIP to run the dashboard in demo mode. The full dataset `data/Meesho.csv` is intentionally not included.

## Run locally

```bash
pip install -r requirements.txt
pytest -q
streamlit run app.py
```

The app expects `data/sample_reviews.csv` or `data/Meesho.csv`. If the saved model is absent or incompatible, it trains a model from the available data.

## Dataset note

The sample contains Google Play app reviews, not product listings or sales data. Verify the original source's licence and collection terms before redistributing the sample in a public repository.

## Limitations

- Complaint themes use keyword rules and can be noisy.
- Sentiment labels are derived from star ratings; they do not directly measure customer satisfaction.
- Review collection methods can affect observed trends.
