# ============================================================
#   Fake News Detection — Streamlit Web App
#   Run: streamlit run app.py
# ============================================================

import streamlit as st
import re
import pickle
import os
import nltk
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

STOP_WORDS = set(stopwords.words("english"))

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered",
)

st.title("📰 Fake News Detection System")
st.caption("ML Lab Project — NLP + Classification")

st.markdown("---")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    return " ".join(tokens)

# ── Load or train model ──────────────────────────────────────
@st.cache_resource
def load_model():
    if os.path.exists("models/best_model.pkl"):
        with open("models/best_model.pkl", "rb") as f:
            return pickle.load(f)
    # Train on the fly with synthetic data
    import numpy as np
    import pandas as pd
    from sklearn.pipeline import Pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    real_samples = [
        "Scientists discover new treatment researchers university published findings peer reviewed journal",
        "Government announces new infrastructure spending plan official documents confirm policy change",
        "Stock markets rise on positive economic data analysts report quarterly earnings growth",
        "Climate summit reaches landmark carbon reduction agreement world leaders united nations",
        "New vaccine shows promising results clinical trials thousands participants independently verified",
    ] * 100

    fake_samples = [
        "SHOCKING SECRET government hiding alien technology cures all diseases SHARE BEFORE DELETED",
        "WARNING SUPPRESSED information wake up sheeple forward everyone elites dont want you know TRUTH",
        "EXPOSED big pharma hiding cancer cure one weird trick doctors dont want you know",
        "BREAKING celebrity reveals shocking hollywood secret ritual deep state caught rigging election",
        "Bill Gates planning population reduction through vaccines mind control chips COVID",
    ] * 100

    texts  = real_samples + fake_samples
    labels = [1] * len(real_samples) + [0] * len(fake_samples)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)),
        ("clf",   LogisticRegression(max_iter=500, random_state=42)),
    ])
    pipeline.fit(texts, labels)
    return pipeline

model = load_model()

# ── Input ────────────────────────────────────────────────────
st.subheader("Analyze an article")

news_input = st.text_area(
    "Paste a news headline or article text:",
    height=160,
    placeholder="e.g. Scientists publish new research on climate change...",
)

examples = {
    "Real example": "Federal Reserve keeps interest rates unchanged citing stable inflation expectations based on economic data",
    "Fake example": "SHOCKING: Secret cure hidden by Big Pharma!!! SHARE before this gets DELETED!!!",
}

col1, col2 = st.columns(2)
if col1.button("Try real example"):
    news_input = examples["Real example"]
if col2.button("Try fake example"):
    news_input = examples["Fake example"]

if st.button("Analyze", type="primary") and news_input.strip():
    cleaned = clean_text(news_input)

    prediction  = model.predict([cleaned])[0]
    proba       = model.predict_proba([cleaned])[0]
    confidence  = max(proba) * 100
    label       = "REAL NEWS" if prediction == 1 else "FAKE NEWS"
    color       = "green" if prediction == 1 else "red"
    icon        = "✅" if prediction == 1 else "🚨"

    st.markdown("---")
    st.markdown(f"### {icon} Result: :{color}[**{label}**]")

    fake_pct = round(proba[0] * 100, 1)
    real_pct = round(proba[1] * 100, 1)

    col_a, col_b = st.columns(2)
    col_a.metric("Fake probability",  f"{fake_pct}%")
    col_b.metric("Real probability",  f"{real_pct}%")

    st.progress(int(real_pct))
    st.caption(f"Model confidence: {confidence:.1f}%")

    with st.expander("What the model analyzed"):
        st.text(cleaned[:500] + ("..." if len(cleaned) > 500 else ""))

    # Fake signals
    exclamations = news_input.count("!")
    caps_words   = sum(1 for w in news_input.split() if w.isupper() and len(w) > 2)
    if exclamations > 2 or caps_words > 3:
        st.warning(f"Clickbait signals detected: {exclamations} exclamation marks, {caps_words} ALL-CAPS words")

st.markdown("---")
st.caption("Built with scikit-learn · TF-IDF · Logistic Regression")
