import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

df = pd.read_csv("sentiment_dataset.csv")
print(df.head())

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]
    return ' '.join(words)

df['clean_text'] = df['text'].apply(preprocess_text)

print("\nPreprocessed Text:")
print(df[['text', 'clean_text']].head())

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['clean_text'])
y = df['sentiment']

print("\nTF-IDF Shape:")
print(X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("\nModel training completed successfully!")

y_pred = model.predict(X_test)

print("\nPredictions:")
print(y_pred)

print("\nActual Labels:")
print(y_test.values)

f1 = f1_score(y_test, y_pred, average='weighted')

print("\nWeighted F1-Score:")
print(f1)

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

import matplotlib.pyplot as plt
import seaborn as sns

labels = ['negative', 'neutral', 'positive']

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    xticklabels=labels,
    yticklabels=labels
)

plt.xlabel('Predicted Sentiment')
plt.ylabel('Actual Sentiment')
plt.title('Sentiment Classification - Confusion Matrix')
plt.show()

new_text = input("\nEnter a sentence: ")

clean_new_text = preprocess_text(new_text)
new_text_tfidf = vectorizer.transform([clean_new_text])
prediction = model.predict(new_text_tfidf)

print("\nPredicted Sentiment:", prediction[0])
