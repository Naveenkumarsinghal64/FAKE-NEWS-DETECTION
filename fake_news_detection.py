# ============================================================
#   Fake News Detection System
#   ML Lab Project | NLP + Classification
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_curve, auc, roc_auc_score
)
from sklearn.pipeline import Pipeline

import nltk
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
from nltk.corpus import stopwords

# ── 1. Load Dataset ─────────────────────────────────────────
# Dataset: https://www.kaggle.com/c/fake-news/data
# Download true.csv and fake.csv from Kaggle, place in data/ folder
# OR use the synthetic dataset generator below for testing

def load_kaggle_data():
    """Load Kaggle Fake News dataset (true.csv + fake.csv)."""
    try:
        true_df  = pd.read_csv("data/true.csv")
        fake_df  = pd.read_csv("data/fake.csv")
        true_df["label"] = 1   # 1 = Real
        fake_df["label"] = 0   # 0 = Fake
        df = pd.concat([true_df, fake_df], ignore_index=True)
        df = df[["title", "text", "label"]].dropna()
        df["content"] = df["title"] + " " + df["text"]
        print(f"Loaded dataset: {len(df)} articles")
        return df
    except FileNotFoundError:
        print("Kaggle data not found. Generating synthetic dataset for demo...")
        return generate_synthetic_data()


def generate_synthetic_data(n=2000):
    """Generate a synthetic dataset for demonstration."""
    np.random.seed(42)

    real_headlines = [
        "Scientists discover new treatment for Alzheimer's disease",
        "Government announces new infrastructure spending plan",
        "Stock markets rise on positive economic data",
        "Climate summit reaches landmark carbon reduction agreement",
        "New study links exercise to improved mental health",
        "Tech company reports record quarterly earnings",
        "Researchers develop more efficient solar panel technology",
        "Central bank holds interest rates steady amid inflation concerns",
        "World leaders gather for annual UN General Assembly",
        "New vaccine shows promising results in clinical trials",
    ]

    fake_headlines = [
        "SHOCKING: Secret cure for cancer hidden by Big Pharma!",
        "Government installing mind control chips in COVID vaccines",
        "BREAKING: Celebrity reveals shocking Hollywood secret ritual",
        "Scientists ADMIT the Earth is actually flat all along",
        "Bill Gates planning global population reduction through 5G",
        "Doctors DON'T want you to know this one weird trick",
        "EXPOSED: The truth they don't want you to see!!!",
        "Alien technology found in government warehouse leaked",
        "This man cured diabetes in 3 days with kitchen ingredient",
        "Deep state caught rigging election with voting machines",
    ]

    real_texts = [
        "Researchers at leading universities have published findings in peer-reviewed journals. "
        "The study involved thousands of participants over several years and was independently verified.",
        "Official government documents confirm the policy change. Multiple credible sources have "
        "verified the information through standard journalistic practices.",
    ]

    fake_texts = [
        "A SHOCKING revelation has come to light that mainstream media won't cover!!! "
        "Share this before it gets DELETED! The elites don't want you to know the TRUTH!",
        "WARNING: This information is being SUPPRESSED!!! Wake up sheeple!!! "
        "Forward to everyone you know before they take this down!!!",
    ]

    data = []
    for _ in range(n // 2):
        headline = np.random.choice(real_headlines)
        text     = np.random.choice(real_texts)
        noise    = " ".join(np.random.choice(["study", "research", "data", "report", "source"], 20))
        data.append({"content": headline + " " + text + " " + noise, "label": 1})

    for _ in range(n // 2):
        headline = np.random.choice(fake_headlines)
        text     = np.random.choice(fake_texts)
        noise    = " ".join(np.random.choice(["SHOCKING", "SECRET", "EXPOSED", "TRUTH", "HIDDEN"], 20))
        data.append({"content": headline + " " + text + " " + noise, "label": 0})

    df = pd.DataFrame(data).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Synthetic dataset generated: {len(df)} articles")
    return df


# ── 2. Text Preprocessing ───────────────────────────────────

STOP_WORDS = set(stopwords.words("english"))

def clean_text(text):
    """Clean and normalize raw text."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)          # Remove URLs
    text = re.sub(r"<.*?>", "", text)                    # Remove HTML tags
    text = re.sub(r"[^a-z\s]", "", text)                 # Keep only letters
    text = re.sub(r"\s+", " ", text).strip()             # Normalize whitespace
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    return " ".join(tokens)


# ── 3. Exploratory Data Analysis ────────────────────────────

def run_eda(df):
    """Visualize dataset statistics."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Fake News Detection — Exploratory Data Analysis", fontsize=14, fontweight="bold")

    # Class distribution
    counts = df["label"].value_counts()
    axes[0].bar(["Fake (0)", "Real (1)"], counts.values, color=["#E24B4A", "#1D9E75"], edgecolor="white")
    axes[0].set_title("Class Distribution")
    axes[0].set_ylabel("Count")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 20, str(v), ha="center", fontweight="bold")

    # Article length distribution
    df["text_len"] = df["content_clean"].apply(lambda x: len(x.split()))
    for label, color, name in zip([0, 1], ["#E24B4A", "#1D9E75"], ["Fake", "Real"]):
        subset = df[df["label"] == label]["text_len"]
        axes[1].hist(subset, bins=40, alpha=0.6, color=color, label=name)
    axes[1].set_title("Article Length Distribution")
    axes[1].set_xlabel("Word Count")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()

    # Top exclamation/caps usage proxy
    df["caps_ratio"] = df["content"].apply(
        lambda x: sum(1 for c in str(x) if c.isupper()) / max(len(str(x)), 1)
    )
    fake_caps = df[df["label"] == 0]["caps_ratio"]
    real_caps = df[df["label"] == 1]["caps_ratio"]
    axes[2].boxplot([fake_caps, real_caps], labels=["Fake", "Real"],
                    patch_artist=True,
                    boxprops=dict(facecolor="#E6F1FB"),
                    medianprops=dict(color="#185FA5", linewidth=2))
    axes[2].set_title("Uppercase Ratio (Fake vs Real)")
    axes[2].set_ylabel("Ratio of Uppercase Letters")

    plt.tight_layout()
    plt.savefig("outputs/eda.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("EDA saved to outputs/eda.png")


# ── 4. Model Training & Evaluation ──────────────────────────

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    "Naive Bayes":         MultinomialNB(alpha=0.1),
    "Linear SVM":          LinearSVC(C=1.0, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
}


def train_and_evaluate(X_train, X_test, y_train, y_test, vectorizer):
    """Train all models and collect metrics."""
    results = {}

    for name, model in MODELS.items():
        pipeline = Pipeline([
            ("tfidf", vectorizer),
            ("clf",   model),
        ])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=["Fake", "Real"], output_dict=True)

        results[name] = {
            "pipeline":  pipeline,
            "accuracy":  acc,
            "precision": report["weighted avg"]["precision"],
            "recall":    report["weighted avg"]["recall"],
            "f1":        report["weighted avg"]["f1-score"],
            "y_pred":    y_pred,
        }
        print(f"  {name:<22} | Accuracy: {acc:.4f} | F1: {report['weighted avg']['f1-score']:.4f}")

    return results


# ── 5. Visualize Results ─────────────────────────────────────

def plot_results(results, X_test, y_test, vectorizer):
    """Plot model comparison, confusion matrix, and ROC curves."""
    names     = list(results.keys())
    metrics   = ["accuracy", "precision", "recall", "f1"]
    colors    = ["#378ADD", "#1D9E75", "#EF9F27", "#E24B4A"]

    # Model comparison bar chart
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Model Performance Comparison", fontsize=14, fontweight="bold")

    x = np.arange(len(names))
    width = 0.2
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        vals = [results[n][metric] for n in names]
        axes[0].bar(x + i * width, vals, width, label=metric.capitalize(), color=color, alpha=0.85)
    axes[0].set_xticks(x + width * 1.5)
    axes[0].set_xticklabels(names, rotation=15, ha="right")
    axes[0].set_ylim(0.5, 1.05)
    axes[0].set_ylabel("Score")
    axes[0].legend()
    axes[0].set_title("Metrics per Model")

    # Confusion matrix for best model
    best_name = max(results, key=lambda n: results[n]["accuracy"])
    best_pred = results[best_name]["y_pred"]
    cm = confusion_matrix(y_test, best_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1],
                xticklabels=["Fake", "Real"], yticklabels=["Fake", "Real"])
    axes[1].set_title(f"Confusion Matrix — {best_name}")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig("outputs/model_comparison.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Model comparison saved to outputs/model_comparison.png")

    return best_name


# ── 6. Predict New Articles ──────────────────────────────────

def predict_article(text, pipeline):
    """Predict if a single article is fake or real."""
    cleaned   = clean_text(text)
    prediction = pipeline.predict([cleaned])[0]
    label      = "REAL" if prediction == 1 else "FAKE"

    try:
        proba = pipeline.predict_proba([cleaned])[0]
        confidence = max(proba) * 100
    except AttributeError:
        confidence = None

    print(f"\n{'='*55}")
    print(f"  Prediction : {label}")
    if confidence:
        print(f"  Confidence : {confidence:.1f}%")
    print(f"{'='*55}")
    return label, confidence


# ── 7. Main Pipeline ─────────────────────────────────────────

def main():
    print("\n" + "="*55)
    print("   FAKE NEWS DETECTION SYSTEM")
    print("="*55 + "\n")

    # Load data
    df = load_kaggle_data()

    # Preprocess
    print("\n[1/5] Preprocessing text...")
    df["content_clean"] = df["content"].apply(clean_text)

    # EDA
    print("[2/5] Running EDA...")
    run_eda(df)

    # Split
    print("[3/5] Splitting dataset...")
    X = df["content_clean"]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    # Vectorizer
    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )

    # Train
    print("\n[4/5] Training models...")
    results = train_and_evaluate(X_train, X_test, y_train, y_test, vectorizer)

    # Visualize
    print("\n[5/5] Generating visualizations...")
    best_name = plot_results(results, X_test, y_test, vectorizer)
    best_pipeline = results[best_name]["pipeline"]

    print(f"\nBest Model: {best_name} (Accuracy: {results[best_name]['accuracy']:.4f})")

    # Demo predictions
    print("\n--- Demo Predictions ---")
    samples = [
        "Scientists publish new research on climate change in Nature journal with peer-reviewed data",
        "SHOCKING SECRET: Government hiding alien technology that cures all diseases!!! SHARE BEFORE DELETED!!!",
        "Federal Reserve keeps interest rates unchanged citing stable inflation expectations",
        "EXPOSED: The ONE trick Big Pharma doesn't want you to know about cancer cure!!!",
    ]
    for s in samples:
        print(f"\nArticle: {s[:70]}...")
        predict_article(s, best_pipeline)

    print("\nProject complete! Check outputs/ folder for visualizations.\n")
    return best_pipeline


if __name__ == "__main__":
    best_model = main()
