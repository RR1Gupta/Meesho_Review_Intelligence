"""Binary sentiment classifier with cross-validation and evaluation."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from utils.preprocess import normalize_text

RANDOM_STATE = 42


def binary_dataset(df):
    """Return texts and labels: 1=positive, 0=negative; neutral reviews are dropped."""
    sub = df[df["sentiment"].isin(["positive", "negative"])]
    return sub["text_norm"], (sub["sentiment"] == "positive").astype(int), sub


def make_pipeline(clf):
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9,
                            sublinear_tf=True, max_features=60000)
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def _metrics(y_true, y_pred, y_score=None):
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "f1_negative": float(f1_score(y_true, y_pred, pos_label=0)),
        "f1_positive": float(f1_score(y_true, y_pred, pos_label=1)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return out


def top_features(model, k=15):
    names = model.named_steps["tfidf"].get_feature_names_out()
    coef = model.named_steps["clf"].coef_[0]
    order = np.argsort(coef)
    return {
        "negative": [(str(names[i]), float(coef[i])) for i in order[:k]],
        "positive": [(str(names[i]), float(coef[i])) for i in order[::-1][:k]],
    }


def train_sentiment_model(df, min_rows=500, min_per_class=50, cv_folds=5,
                          temporal_cutoff="2024-01-01"):
    texts, y, sub = binary_dataset(df)
    counts = y.value_counts()
    if len(sub) < min_rows or len(counts) < 2 or int(counts.min()) < min_per_class:
        return {"trained": False, "reason": "Not enough labelled reviews in both classes."}

    X_tr, X_te, y_tr, y_te = train_test_split(
        texts, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    cv = {}
    dummy = make_pipeline(DummyClassifier(strategy="most_frequent"))
    cv["Majority-class baseline"] = cross_val_score(dummy, X_tr, y_tr, cv=skf, scoring="f1_macro")
    cv["Complement Naive Bayes"] = cross_val_score(
        make_pipeline(ComplementNB(alpha=0.5)), X_tr, y_tr, cv=skf,
        scoring="f1_macro", n_jobs=-1
    )
    cv["Linear SVM"] = cross_val_score(
        make_pipeline(LinearSVC(C=0.5, class_weight="balanced")), X_tr, y_tr, cv=skf,
        scoring="f1_macro", n_jobs=-1
    )
    grid = GridSearchCV(
        make_pipeline(LogisticRegression(solver="liblinear", class_weight="balanced")),
        param_grid={"clf__C": [0.5, 1, 2, 5]},
        scoring="f1_macro", cv=skf, n_jobs=-1,
    )
    grid.fit(X_tr, y_tr)
    best_C = float(grid.best_params_["clf__C"])
    cv["Logistic Regression (tuned)"] = np.array([
        grid.cv_results_[f"split{i}_test_score"][grid.best_index_] for i in range(cv_folds)
    ])
    cv_table = [
        {"model": name, "cv_macro_f1_mean": float(scores.mean()),
         "cv_macro_f1_std": float(scores.std())}
        for name, scores in cv.items()
    ]

    final = grid.best_estimator_
    baseline = make_pipeline(DummyClassifier(strategy="most_frequent")).fit(X_tr, y_tr)
    pred = final.predict(X_te)
    proba = final.predict_proba(X_te)[:, 1]
    result = {
        "trained": True,
        "task": "Positive (4-5 stars) vs negative (1-2 stars); 3-star reviews excluded",
        "rows_used": int(len(sub)),
        "class_counts": {"negative": int(counts.get(0, 0)), "positive": int(counts.get(1, 0))},
        "train_rows": int(len(X_tr)),
        "test_rows": int(len(X_te)),
        "cv_folds": cv_folds,
        "best_C": best_C,
        "cv_comparison": cv_table,
        "baseline_holdout": _metrics(y_te, baseline.predict(X_te)),
        "model_holdout": _metrics(y_te, pred, proba),
        "top_features": top_features(final),
        "temporal_check": {"ran": False, "reason": "not enough data on both sides of cutoff"},
        "model": final,
    }
    cutoff = pd.Timestamp(temporal_cutoff)
    older, newer = sub["review_time"] < cutoff, sub["review_time"] >= cutoff
    yo, yn = y[older], y[newer]
    if older.sum() >= 200 and newer.sum() >= 200 and yo.nunique() == 2 and yn.nunique() == 2:
        temporal_model = make_pipeline(LogisticRegression(
            solver="liblinear", class_weight="balanced", C=best_C
        ))
        temporal_model.fit(texts[older], yo)
        temporal_pred = temporal_model.predict(texts[newer])
        temporal_score = temporal_model.predict_proba(texts[newer])[:, 1]
        result["temporal_check"] = {
            "ran": True, "cutoff": str(cutoff.date()),
            "train_rows": int(older.sum()), "test_rows": int(newer.sum()),
            "metrics": _metrics(yn, temporal_pred, temporal_score),
        }
    return result


def predict_sentiment(model, text):
    p = float(model.predict_proba([normalize_text(text)])[0, 1])
    label = "uncertain / mixed" if 0.40 <= p <= 0.60 else ("positive" if p > 0.5 else "negative")
    return {"label": label, "positive_probability": p}


def explain_prediction(model, text, k=5):
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    x = vec.transform([normalize_text(text)]).tocoo()
    names = vec.get_feature_names_out()
    contrib = [(str(names[c]), float(v * clf.coef_[0][c])) for c, v in zip(x.col, x.data)]
    contrib.sort(key=lambda item: item[1])
    return {
        "negative": [item for item in contrib if item[1] < 0][:k],
        "positive": [item for item in reversed(contrib) if item[1] > 0][:k],
    }
