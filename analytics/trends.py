"""Descriptive trend and reply analytics."""
import numpy as np
import pandas as pd


def monthly_trend(df, min_reviews=30):
    """Monthly volume, average rating and negative share (months below min_reviews dropped)."""
    out = (
        df.groupby("month")
        .agg(
            reviews=("score", "size"),
            avg_score=("score", "mean"),
            negative_share=("sentiment", lambda s: float((s == "negative").mean() * 100)),
        )
        .reset_index()
    )
    return out[out["reviews"] >= min_reviews].reset_index(drop=True)


def yearly_summary(df):
    return (
        df.groupby("year")
        .agg(
            reviews=("score", "size"),
            avg_score=("score", "mean"),
            negative_share=("sentiment", lambda s: float((s == "negative").mean() * 100)),
            positive_share=("sentiment", lambda s: float((s == "positive").mean() * 100)),
        )
        .reset_index()
    )


def reply_stats(df):
    """Company-reply statistics. Negative latencies are excluded from latency stats."""
    replied = df[df["has_reply"]]
    lat = replied["reply_latency_hours"].dropna()
    valid_lat = lat[lat >= 0]
    top5_share = np.nan
    if len(replied):
        top5_share = float(replied["reply_text"].value_counts().head(5).sum() / len(replied))
    return {
        "reply_rate": float(df["has_reply"].mean()) if len(df) else np.nan,
        "top5_template_share": top5_share,
        "unique_reply_texts": int(replied["reply_text"].nunique()),
        "median_latency_hours": float(valid_lat.median()) if len(valid_lat) else np.nan,
        "share_negative_latency": float((lat < 0).mean()) if len(lat) else np.nan,
    }


def reply_rate_by_score(df):
    return df.groupby("score").agg(reviews=("score", "size"), reply_rate=("has_reply", "mean")).reset_index()


def most_helpful(df, sentiment="negative", n=10):
    cols = ["review_time", "score", "thumbs_up", "content"]
    return df[df["sentiment"] == sentiment].sort_values("thumbs_up", ascending=False).head(n)[cols]
