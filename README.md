# Fake News Detection System

This project uses Machine Learning and Natural Language Processing (NLP) to classify news articles as Fake or Real.

---

## Features

* Text preprocessing using NLP
* Exploratory Data Analysis (EDA)
* TF-IDF vectorization
* Machine learning models (Logistic Regression, etc.)
* Model evaluation using accuracy and F1-score
* Optional Streamlit-based UI

---

## Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* NLTK
* Matplotlib, Seaborn
* Streamlit

---

## Project Structure

```
Fake-News-Detection/
│
├── data/                    # Dataset (not included)
├── outputs/                 # Generated graphs and results
├── app.py                   # UI application
├── fake_news_detection.py   # Main ML pipeline
├── requirements.txt
├── README.md
```

---

## Dataset

Dataset is not included due to size.

Download from:
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

After downloading, place:

* Fake.csv
* True.csv

inside the `data/` folder.

---

## Installation

```
pip install -r requirements.txt
```

---

## Usage

Run the main pipeline:

```
python fake_news_detection.py
```

Run the UI (optional):

```
streamlit run app.py
```

---

## Output

* EDA visualizations saved in `outputs/`
* Model comparison results
* Accuracy and F1-score displayed in terminal

---

## Results

* Approx. 98% accuracy achieved
* Model trained on balanced dataset

---

## Limitations

* Performs best on longer news articles
* Short headlines may not be classified accurately
* Not a real-world fact verification system

---

## Future Improvements

* Use deep learning models (LSTM, BERT)
* Integrate live news APIs
* Improve UI and user experience
* Deploy as a web application

---

## Author

Naveen Singhal
