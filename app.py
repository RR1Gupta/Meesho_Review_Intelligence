"""Streamlit dashboard for Meesho app-review analysis."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import sklearn
import streamlit as st

from analytics.sentiment_model import binary_dataset, explain_prediction, make_pipeline, predict_sentiment
from analytics.topics import COMPLAINT_PATTERNS, complaint_summary, discover_topics, tag_complaints
from analytics.trends import monthly_trend, most_helpful, reply_rate_by_score, reply_stats, yearly_summary
from utils.preprocess import clean_reviews

st.set_page_config(page_title="Meesho Review Intelligence", page_icon="🛍️", layout="wide")
FULL_CSV = Path("data/Meesho.csv")
SAMPLE_CSV = Path("data/sample_reviews.csv")
MODEL_PATH = Path("models/sentiment_model.joblib")
METRICS_PATH = Path("reports/metrics.json")
TOPICS_PATH = Path("reports/topics.json")


@st.cache_data(show_spinner="Loading and cleaning reviews...")
def load_data():
    path = FULL_CSV if FULL_CSV.exists() else SAMPLE_CSV
    if not path.exists():
        raise FileNotFoundError("Add data/Meesho.csv or data/sample_reviews.csv.")
    df, report = clean_reviews(pd.read_csv(path))
    return df, report, path.name


@st.cache_resource(show_spinner="Loading sentiment model...")
def load_model(_df, trained_with, best_c):
    if trained_with == sklearn.__version__ and MODEL_PATH.exists():
        try:
            import joblib
            return joblib.load(MODEL_PATH)
        except Exception:
            pass
    from sklearn.linear_model import LogisticRegression
    texts, y, _ = binary_dataset(_df)
    return make_pipeline(LogisticRegression(
        solver="liblinear", class_weight="balanced", C=best_c
    )).fit(texts, y)


try:
    data, clean_report, source_name = load_data()
except Exception as exc:
    st.error(f"Could not load data: {exc}")
    st.stop()

metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
model = load_model(data, metrics.get("sklearn_version", ""), float(metrics.get("best_C", 2.0)))
st.title("🛍️ Meesho Review Intelligence")
st.caption("NLP analysis of Google Play reviews of the Meesho app — not product listings.")
if source_name == SAMPLE_CSV.name:
    st.info(f"Demo mode: using {len(data):,} sample reviews.")

st.sidebar.header("Filters")
dmin, dmax = data["review_time"].min().date(), data["review_time"].max().date()
date_range = st.sidebar.date_input("Review date range", (dmin, dmax), min_value=dmin, max_value=dmax)
stars = st.sidebar.multiselect("Star rating", [1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5])
query = st.sidebar.text_input("Search review text")
flt = data[data["score"].isin(stars)]
if isinstance(date_range, tuple) and len(date_range) == 2:
    flt = flt[(flt["review_time"].dt.date >= date_range[0]) & (flt["review_time"].dt.date <= date_range[1])]
if query.strip():
    flt = flt[flt["text_norm"].str.contains(query.strip().lower(), regex=False)]
if flt.empty:
    st.warning("No reviews match the filters.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Reviews", f"{len(flt):,}")
c2.metric("Average rating", f"{flt['score'].mean():.2f} / 5")
c3.metric("Negative (1-2★)", f"{(flt['sentiment'] == 'negative').mean() * 100:.1f}%")
c4.metric("Company reply rate", f"{flt['has_reply'].mean() * 100:.1f}%")

tabs = st.tabs(["Overview", "Trends", "Complaints", "Sentiment Predictor", "Replies", "Model Card", "Data"])
with tabs[0]:
    dist = flt["score"].value_counts().sort_index().rename_axis("Stars").reset_index(name="Reviews")
    st.plotly_chart(px.bar(dist, x="Stars", y="Reviews", title="Rating distribution"), use_container_width=True)
    st.subheader("Most-upvoted negative reviews")
    st.dataframe(most_helpful(flt, "negative", 10), use_container_width=True, hide_index=True)
with tabs[1]:
    mt = monthly_trend(flt, min_reviews=20)
    if mt.empty:
        st.info("Not enough reviews per month under these filters.")
    else:
        st.plotly_chart(px.line(mt, x="month", y="avg_score", markers=True, title="Average rating by month"), use_container_width=True)
        st.plotly_chart(px.line(mt, x="month", y="negative_share", markers=True, title="Negative-review share (%)"), use_container_width=True)
        st.plotly_chart(px.bar(mt, x="month", y="reviews", title="Review volume by month"), use_container_width=True)
    st.dataframe(yearly_summary(flt).round(2), use_container_width=True, hide_index=True)
    st.caption("Trends are descriptive; review collection methods can affect year-to-year shares.")
with tabs[2]:
    neg = tag_complaints(flt[flt["sentiment"] == "negative"])
    if neg.empty:
        st.info("No negative reviews under these filters.")
    else:
        st.plotly_chart(px.bar(complaint_summary(neg), x="share_of_negative_%", y="category",
                               orientation="h", title="Complaint themes (multi-label)"), use_container_width=True)
        st.caption("Keyword-based heuristic; a review may match multiple themes and some matches are noisy.")
        pick = st.selectbox("Show examples for", list(COMPLAINT_PATTERNS))
        for _, row in neg[neg[f"cat::{pick}"].astype(bool)].sort_values("thumbs_up", ascending=False).head(5).iterrows():
            st.markdown(f"> {row['content'][:400]}  \n*{row['score']}★ · 👍 {int(row['thumbs_up'])}*")
    topics = json.loads(TOPICS_PATH.read_text()) if TOPICS_PATH.exists() else discover_topics(
        data.loc[data["sentiment"] == "negative", "text_norm"]
    )
    if topics:
        st.subheader("Discovered topics")
        st.dataframe(pd.DataFrame([{"topic": t["topic"], "reviews": t["documents"],
                                    "top words": ", ".join(t["top_words"])} for t in topics]),
                     use_container_width=True, hide_index=True)
with tabs[3]:
    st.write("Paste a review to estimate whether its tone is positive or negative.")
    examples = {
        "Negative": "Worst app. Received a fake product and no refund. Customer care is useless.",
        "Positive": "Very good app, great quality products at low price and fast delivery.",
        "Mixed": "Products are cheap but delivery was late and quality is not good.",
    }
    choice = st.radio("Try an example", ["Custom"] + list(examples), horizontal=True)
    review = st.text_area("Review text", value=examples.get(choice, ""), height=120)
    if st.button("Predict", type="primary", disabled=not review.strip()):
        out = predict_sentiment(model, review)
        p = out["positive_probability"]
        st.metric("Prediction", out["label"].title())
        st.caption(f"P(positive) = {p:.2f}")
        st.progress(min(max(p, 0.0), 1.0))
        why = explain_prediction(model, review)
        a, b = st.columns(2)
        a.write("**Pushed towards positive**")
        a.write("\n".join(f"- {w} (+{v:.2f})" for w, v in why["positive"]) or "-")
        b.write("**Pushed towards negative**")
        b.write("\n".join(f"- {w} ({v:.2f})" for w, v in why["negative"]) or "-")
    st.caption("The model predicts review tone, not product quality or sales.")
with tabs[4]:
    rs = reply_stats(flt)
    a, b, c = st.columns(3)
    a.metric("Reply rate", f"{rs['reply_rate'] * 100:.1f}%")
    b.metric("Top-5 templates cover", f"{rs['top5_template_share'] * 100:.0f}%")
    c.metric("Median reply latency", f"{rs['median_latency_hours']:.1f} h")
    rr = reply_rate_by_score(flt)
    rr["reply_rate"] = (rr["reply_rate"] * 100).round(1)
    st.plotly_chart(px.bar(rr, x="score", y="reply_rate", title="Reply rate by star rating (%)"), use_container_width=True)
with tabs[5]:
    if not metrics.get("trained"):
        st.info("Model metrics are not available. Run model training to generate reports/metrics.json.")
    else:
        st.write(f"**Task:** {metrics['task']}")
        st.write(f"**Rows:** {metrics['rows_used']:,}; stratified 80/20 split; {metrics['cv_folds']}-fold CV.")
        st.dataframe(pd.DataFrame(metrics["cv_comparison"]).round(4), use_container_width=True, hide_index=True)
        h, base = metrics["model_holdout"], metrics["baseline_holdout"]
        a, b, c = st.columns(3)
        a.metric("Hold-out macro-F1", f"{h['macro_f1']:.3f}")
        a.caption(f"Majority-class baseline: {base['macro_f1']:.3f}")
        b.metric("Accuracy", f"{h['accuracy']:.3f}")
        c.metric("ROC-AUC", f"{h.get('roc_auc', float('nan')):.3f}")
        st.warning("Labels come from star ratings; this measures agreement with rating-derived labels, not true satisfaction.")
with tabs[6]:
    st.write(f"{len(flt):,} reviews match. Cleaning report: {clean_report}")
    cols = ["review_time", "score", "sentiment", "thumbs_up", "content", "has_reply"]
    st.dataframe(flt[cols].head(500), use_container_width=True, hide_index=True)
    st.download_button("Download filtered CSV", flt[cols].to_csv(index=False).encode("utf-8"),
                       "meesho_reviews_filtered.csv", "text/csv")
