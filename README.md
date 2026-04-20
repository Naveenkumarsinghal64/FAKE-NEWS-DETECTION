# Fake News Detection System
### ML Lab Project | NLP + Text Classification

---

## Project Structure
```
fake_news_detection/
├── fake_news_detection.py   # Main ML pipeline
├── app.py                   # Streamlit web app
├── requirements.txt         # Dependencies
├── data/                    # Place dataset here
│   ├── true.csv             # Real news articles (Kaggle)
│   └── fake.csv             # Fake news articles (Kaggle)
├── models/                  # Saved trained models
└── outputs/                 # Generated plots & reports
```

---

## Dataset
Download from Kaggle: https://www.kaggle.com/c/fake-news/data
- `true.csv` — ~21,000 real news articles
- `fake.csv` — ~23,000 fake news articles

If dataset not found, a **synthetic demo dataset** is auto-generated.

---

## Setup & Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run main ML pipeline
python fake_news_detection.py

# Launch interactive web app
streamlit run app.py
```

---

## Algorithms Used
| Model               | Vectorizer | Notes                        |
|---------------------|-----------|-------------------------------|
| Logistic Regression | TF-IDF    | Fast, interpretable, strong   |
| Naive Bayes         | TF-IDF    | Simple probabilistic baseline |
| Linear SVM          | TF-IDF    | Great for text classification |
| Random Forest       | TF-IDF    | Ensemble, handles noise well  |

---

## Pipeline Overview
```
Raw Text
   ↓
Text Cleaning (lowercase, remove URLs, stopwords)
   ↓
TF-IDF Vectorization (unigrams + bigrams)
   ↓
Model Training (4 classifiers compared)
   ↓
Evaluation (Accuracy, Precision, Recall, F1)
   ↓
Confusion Matrix + ROC Curve
   ↓
Prediction on New Articles
```

---

## Key Features
- Automated text preprocessing with NLTK
- TF-IDF with bigrams for richer features
- 4 model comparison with metrics table
- Confusion matrix & model comparison plots
- Clickbait signal detection (CAPS, exclamation marks)
- Streamlit web app for live predictions
- Synthetic data fallback for demo without Kaggle

---

## Expected Results (on Kaggle dataset)
| Model               | Accuracy |
|---------------------|---------|
| Logistic Regression | ~98%    |
| Linear SVM          | ~99%    |
| Naive Bayes         | ~94%    |
| Random Forest       | ~98%    |
