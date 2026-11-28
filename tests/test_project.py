import numpy as np
import pandas as pd
import pytest

from analytics.sentiment_model import explain_prediction, predict_sentiment, train_sentiment_model
from analytics.topics import COMPLAINT_PATTERNS, complaint_summary, discover_topics, tag_complaints
from analytics.trends import monthly_trend, reply_stats, yearly_summary
from utils.preprocess import clean_reviews, normalize_text, quality_report

POS = ["very good app", "great quality and fast delivery", "love this app", "best shopping experience", "amazing prices easy to use"]
NEG = ["worst app ever", "fake product no refund", "very bad service", "fraud company never delivered", "poor quality not good"]


def make_raw(n=400, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    base = pd.Timestamp("2023-01-01")
    for i in range(n):
        pos = i % 3 == 0
        text = (rng.choice(POS) if pos else rng.choice(NEG)) + f" order {i}"
        ts = int((base + pd.Timedelta(days=int(i * 700 / n))).timestamp() * 1000)
        rows.append({"reviewId": str(i), "content": text,
                     "score": int(rng.choice([4, 5]) if pos else rng.choice([1, 2])),
                     "thumbsUpCount": int(rng.integers(0, 5)), "at": ts,
                     "replyContent": "Thanks" if i % 2 == 0 else None,
                     "repliedAt": ts + 3_600_000 if i % 2 == 0 else None})
    return pd.DataFrame(rows)


def test_clean_rejects_empty_and_missing_columns():
    with pytest.raises(ValueError):
        clean_reviews(pd.DataFrame())
    with pytest.raises(ValueError):
        clean_reviews(pd.DataFrame({"content": ["a"], "score": [5]}))


def test_clean_removes_invalid_and_duplicates():
    raw = pd.DataFrame({
        "content": ["Good app", "good  app", "", "Bad", "Okay"],
        "score": [5, 5, 4, 9, 3],
        "at": [1_690_000_000_000] * 5,
    })
    df, rep = clean_reviews(raw)
    assert rep["rows_invalid_removed"] == 2
    assert rep["rows_duplicate_text_removed"] == 1
    assert len(df) == 2
    assert set(df["sentiment"]) == {"positive", "neutral"}


def test_normalize_text_strips_urls_and_keeps_negation():
    assert normalize_text("NOT Good  https://x.co/abc") == "not good"


def test_reply_latency_and_flags():
    df, _ = clean_reviews(make_raw(60))
    assert df["has_reply"].sum() == 30
    assert (df.loc[df["has_reply"], "reply_latency_hours"].round(2) == 1.0).all()


def test_quality_report_columns():
    df, _ = clean_reviews(make_raw(30))
    assert {"column", "missing_count", "missing_percent"}.issubset(quality_report(df).columns)


def test_complaint_tagging():
    df = pd.DataFrame({"text_norm": ["no refund received", "app keeps crashing on login", "nice"],
                       "thumbs_up": [1, 2, 3]})
    tagged = tag_complaints(df)
    assert tagged.loc[0, "cat::Refund & returns"]
    assert tagged.loc[1, "cat::App bugs & login"]
    assert not tagged.loc[2, "any_category"]
    assert set(complaint_summary(tagged)["category"]) == set(COMPLAINT_PATTERNS)


def test_trends_and_reply_stats():
    df, _ = clean_reviews(make_raw(400))
    assert len(yearly_summary(df)) >= 1
    assert monthly_trend(df, min_reviews=1)["negative_share"].between(0, 100).all()
    assert 0.45 < reply_stats(df)["reply_rate"] < 0.55


def test_model_skips_tiny_data():
    df, _ = clean_reviews(make_raw(40))
    assert train_sentiment_model(df)["trained"] is False


def test_model_learns_separable_data_and_beats_baseline():
    df, _ = clean_reviews(make_raw(600))
    res = train_sentiment_model(df, min_rows=200, min_per_class=30,
                                cv_folds=3, temporal_cutoff="2023-09-01")
    assert res["trained"]
    assert res["model_holdout"]["macro_f1"] > 0.9
    assert res["model_holdout"]["macro_f1"] > res["baseline_holdout"]["macro_f1"] + 0.3
    model = res["model"]
    assert predict_sentiment(model, "worst app fake product no refund")["label"] == "negative"
    assert predict_sentiment(model, "very good app love it")["label"] == "positive"
    assert explain_prediction(model, "worst app", k=3)["negative"]


def test_topics_returns_requested_count():
    texts = ([f"delivery late order cancelled item {i}" for i in range(80)] +
             [f"refund money not received {i}" for i in range(80)])
    topics = discover_topics(texts, n_topics=2, top_words=5)
    assert len(topics) == 2 and len(topics[0]["top_words"]) == 5
