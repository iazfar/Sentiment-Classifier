# Task 2 - Multi-Class Sentiment Classifier

A simple machine-learning based sentiment classifier developed as part of the Progree internship.

## Features
- Text preprocessing
- Stop-word removal
- Lemmatization
- TF-IDF vectorization
- Multi-class sentiment classification
- Logistic Regression
- Weighted F1-score
- Confusion matrix
- New sentence prediction

## Sentiment Classes
Positive, Negative, Neutral

## Files
- `sentiment_classifier.py` - main Python program
- `sentiment_dataset.csv` - sentiment dataset
- `requirements.txt` - required libraries

## Installation
```bash
pip install -r requirements.txt
```

## Run
```bash
python sentiment_classifier.py
```

## Completed Result
- Training samples: 14
- Testing samples: 7
- Weighted F1-score: 0.07142857142857142
- Confusion matrix:
```text
[[0 2 0]
 [1 1 0]
 [0 3 0]]
```

The prototype uses a small dataset, so the F1-score is not representative of a production-quality model. The complete requested ML pipeline runs successfully.
