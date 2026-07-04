import os
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
import joblib

from preprocessing import clean_text
from vectorizer import CustomCountVectorizer
from naive_bayes import CustomMultinomialNB

DATA_PATH = 'data/train.csv'
MODELS_DIR = 'models/'

def main():
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found. Please place the dataset there.")
        return

    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    df.dropna(inplace=True)
    
    # Combine Title and Description (Yielded best results in notebook)
    print("Cleaning text (this may take a minute)...")
    df['text'] = df['title'].apply(clean_text) + " " + df['description'].apply(clean_text)
    
    X = df['text']
    y = df['categories']

    os.makedirs(MODELS_DIR, exist_ok=True)

    pipelines = {
        'tfidf_logreg': Pipeline([
            ('vect', TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2))),
            ('clf', LogisticRegression(max_iter=1000))
        ]),
        'cv_logreg': Pipeline([
            ('vect', CountVectorizer(lowercase=True, stop_words='english')),
            ('clf', LogisticRegression(max_iter=1000))
        ]),
        'tfidf_nb': Pipeline([
            ('vect', TfidfVectorizer(lowercase=True, stop_words='english')),
            ('clf', MultinomialNB())
        ]),
        'cv_nb': Pipeline([
            ('vect', CountVectorizer(lowercase=True, stop_words='english')),
            ('clf', MultinomialNB())
        ])
    }

    for name, pipe in pipelines.items():
        print(f"Training {name}...")
        pipe.fit(X, y)
        joblib.dump(pipe, os.path.join(MODELS_DIR, f'{name}.pkl'))
        print(f"Saved {name}.pkl")

    print("All models trained and saved successfully!")

if __name__ == "__main__":
    main()