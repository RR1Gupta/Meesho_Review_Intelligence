"""Complaint categorisation (transparent keyword taxonomy) and unsupervised topic discovery (NMF)."""
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

COMPLAINT_PATTERNS = {
    "Refund & returns": r"refund|return|replace|exchange|cancel",
    "Delivery & shipping": r"deliver|shipping|shipment|courier|dispatch|not received|never received|didn.?t receive|tracking|\blate\b|\bdelay",
    "Product quality / wrong item": r"quality|damag|broken|defect|waste of|wrong (?:product|item|size)|different product|not as shown|looks different",
    "Fraud / trust": r"fraud|scam|fake|cheat|\bloot|thug",
    "App bugs & login": r"crash|\bbug|glitch|login|log in|\botp\b|error|loading|not open|not working|\bhang|\bslow|\bupdate",
    "Payment & charges": r"payment|\bpaid\b|\bcod\b|cash on delivery|\bupi\b|deduct|charged|extra charge|hidden charge|wallet|transaction",
    "Customer support": r"customer (?:care|service|support)|support|helpline|complaint|no response|nobody|call centre|call center",
    "Reseller / seller issues": r"reseller|resell|supplier|seller|margin|commission|earning|income",
    "Account blocked / banned": r"\bblock|banned|\bban\b|suspend|deactivat|account (?:is |has |got |was )?(?:been )?(?:block|ban|suspend|delet|disabl|clos)",
}


def tag_complaints(df, text_col="text_norm"):
    """Add one boolean column per complaint category (multi-label) plus 'any_category'."""
    out = df.copy()
    cols = []
    for name, pattern in COMPLAINT_PATTERNS.items():
        col = f"cat::{name}"
        out[col] = out[text_col].str.contains(pattern, regex=True, na=False)
        cols.append(col)
    out["any_category"] = out[cols].any(axis=1)
    return out


def complaint_summary(df_negative_tagged):
    """Share of negative reviews mentioning each category, with average thumbs-up."""
    rows = []
    n = max(len(df_negative_tagged), 1)
    for name in COMPLAINT_PATTERNS:
        col = f"cat::{name}"
        mask = df_negative_tagged[col]
        rows.append({
            "category": name,
            "reviews": int(mask.sum()),
            "share_of_negative_%": round(float(mask.sum() / n * 100), 1),
            "avg_thumbs_up": round(float(df_negative_tagged.loc[mask, "thumbs_up"].mean()), 2) if mask.any() else 0.0,
        })
    return pd.DataFrame(rows).sort_values("reviews", ascending=False).reset_index(drop=True)


def discover_topics(texts, n_topics=8, top_words=10, random_state=42):
    """NMF topics on TF-IDF. Returns list of {topic, top_words, documents}."""
    texts = pd.Series(texts).dropna().astype(str)
    if len(texts) < 50:
        return []
    vec = TfidfVectorizer(stop_words="english", max_features=5000, min_df=5, max_df=0.5)
    X = vec.fit_transform(texts)
    nmf = NMF(n_components=n_topics, init="nndsvd", random_state=random_state, max_iter=300)
    W = nmf.fit_transform(X)
    words = np.array(vec.get_feature_names_out())
    assignment = W.argmax(axis=1)
    topics = []
    for i, comp in enumerate(nmf.components_):
        topics.append({
            "topic": i + 1,
            "top_words": words[comp.argsort()[::-1][:top_words]].tolist(),
            "documents": int((assignment == i).sum()),
        })
    return sorted(topics, key=lambda t: t["documents"], reverse=True)
