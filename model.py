"""
model.py
--------
Custom ML model: TF-IDF vectoriser + Logistic Regression classifier.
Handles training, saving, loading, and prediction with confidence scores.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline

from preprocess import preprocess_batch

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "mental_health.csv")
MODEL_DIR   = os.path.join(BASE_DIR, "saved_model")
MODEL_PATH  = os.path.join(MODEL_DIR, "tfidf_lr_model.pkl")

LABELS = ["normal", "stress", "anxiety", "depression"]

# ── Training ─────────────────────────────────────────────────────────────────

def train_model(dataset_path: str = DATASET_PATH) -> dict:
    """
    1. Load dataset
    2. Preprocess text
    3. Train TF-IDF + Logistic Regression pipeline
    4. Save model to disk
    5. Return accuracy metrics
    """
    # Load data
    df = pd.read_csv(dataset_path)
    df.dropna(subset=["text", "label"], inplace=True)
    df["label"] = df["label"].str.lower().str.strip()

    # Preprocess text
    print("Preprocessing text …")
    df["clean_text"] = preprocess_batch(df["text"].tolist())

    X = df["clean_text"]
    y = df["label"]

    # Train / test split (80 / 20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Build sklearn Pipeline (vectoriser + classifier in one object)
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=5000,   # top 5 000 terms by TF-IDF score
            ngram_range=(1, 2),  # unigrams and bigrams
            min_df=1,            # include even rare terms (small dataset)
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=1.0,               # regularisation strength
            solver="lbfgs",
            multi_class="auto",
        )),
    ])

    print("Training Logistic Regression …")
    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred    = pipeline.predict(X_test)
    accuracy  = accuracy_score(y_test, y_pred)
    report    = classification_report(y_test, y_pred, output_dict=True)

    print(f"✅ Training complete | Test accuracy: {accuracy:.2%}")

    # Save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"Model saved → {MODEL_PATH}")

    return {"accuracy": accuracy, "report": report, "pipeline": pipeline}


# ── Loading ───────────────────────────────────────────────────────────────────

def load_model():
    """Load the saved pipeline from disk. Train first if not found."""
    if not os.path.exists(MODEL_PATH):
        print("No saved model found — training now …")
        result = train_model()
        return result["pipeline"]

    with open(MODEL_PATH, "rb") as f:
        pipeline = pickle.load(f)
    return pipeline


# ── Prediction ────────────────────────────────────────────────────────────────

def predict(text: str, pipeline=None) -> dict:
    """
    Predict the mental health category for a single input text.

    Returns:
        {
          "label":       "depression" | "anxiety" | "stress" | "normal",
          "confidence":  0.87,          # probability for predicted class
          "all_probs":   {label: prob, …}   # probabilities for all classes
        }
    """
    if pipeline is None:
        pipeline = load_model()

    # Preprocess input the same way the training data was preprocessed
    clean = preprocess_batch([text])[0]

    label     = pipeline.predict([clean])[0]
    probs     = pipeline.predict_proba([clean])[0]
    classes   = pipeline.classes_

    all_probs = {cls: float(prob) for cls, prob in zip(classes, probs)}
    confidence = float(max(probs))

    return {
        "label":      label,
        "confidence": confidence,
        "all_probs":  all_probs,
    }
