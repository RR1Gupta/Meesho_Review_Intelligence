"""Loading and cleaning of Google Play review data (Meesho.csv)."""
import re

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["content", "score", "at"]
SENTIMENT_MAP = {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"}

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_WS_RE = re.compile(r"\s+")


def normalize_text(text):
    """Lower-case, strip URLs and collapse whitespace. Negations are kept on purpose."""
    return _WS_RE.sub(" ", _URL_RE.sub(" ", str(text).lower())).strip()


def clean_reviews(raw):
    """Validate and clean raw review data. Returns (clean_df, report_dict)."""
    if not isinstance(raw, pd.DataFrame) or raw.empty:
        raise ValueError("Input must be a non-empty DataFrame.")
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = raw.copy()
    report = {"rows_raw": int(len(df))}
    df["content"] = df["content"].astype("string").fillna("").str.strip()
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df["review_time"] = pd.to_datetime(pd.to_numeric(df["at"], errors="coerce"), unit="ms", errors="coerce")
    valid = df["score"].between(1, 5) & (df["content"].str.len() > 0) & df["review_time"].notna()
    report["rows_invalid_removed"] = int((~valid).sum())
    df = df[valid].copy()
    df["score"] = df["score"].astype(int)
    df["text_norm"] = df["content"].map(normalize_text)
    before = len(df)
    df = df.drop_duplicates(subset="text_norm", keep="first")
    report["rows_duplicate_text_removed"] = int(before - len(df))

    thumbs = df["thumbsUpCount"] if "thumbsUpCount" in df.columns else pd.Series(0, index=df.index)
    df["thumbs_up"] = pd.to_numeric(thumbs, errors="coerce").fillna(0).clip(lower=0)
    reply = df["replyContent"] if "replyContent" in df.columns else pd.Series(pd.NA, index=df.index)
    df["reply_text"] = reply.astype("string")
    df["has_reply"] = df["reply_text"].notna() & (df["reply_text"].str.strip().str.len() > 0)
    if "repliedAt" in df.columns:
        replied = pd.to_datetime(pd.to_numeric(df["repliedAt"], errors="coerce"), unit="ms", errors="coerce")
    else:
        replied = pd.Series(pd.NaT, index=df.index)
    df["reply_latency_hours"] = (replied - df["review_time"]).dt.total_seconds() / 3600
    df["sentiment"] = df["score"].map(SENTIMENT_MAP)
    df["word_count"] = df["text_norm"].str.split().str.len()
    df["year"] = df["review_time"].dt.year
    df["month"] = df["review_time"].dt.to_period("M").dt.to_timestamp()
    df = df.sort_values("review_time").reset_index(drop=True)
    report["rows_clean"] = int(len(df))
    return df, report


def quality_report(df):
    """Per-column dtype / missingness summary."""
    return pd.DataFrame({
        "column": df.columns,
        "dtype": [str(df[c].dtype) for c in df.columns],
        "missing_count": [int(df[c].isna().sum()) for c in df.columns],
        "missing_percent": [round(float(df[c].isna().mean() * 100), 2) for c in df.columns],
        "unique_values": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
