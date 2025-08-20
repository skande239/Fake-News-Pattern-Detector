import argparse
import os
import sys
from typing import List, Dict, Any, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier

# Ensure src/ is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
SRC_PATH = os.path.join(PROJECT_ROOT, "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from fnpd import detect_patterns, CATEGORIES  # type: ignore
from fnpd.storage import fetch_texts_and_labels  # type: ignore


LABEL_COLUMNS = list(CATEGORIES)


def compute_cues_for_texts(texts: List[str]) -> Tuple[np.ndarray, List[str]]:
    from fnpd.detector import detect_patterns as dp
    cue_names: List[str] = []
    demo_cues = dp(texts[0])[2] if texts else {}
    cue_names = list(demo_cues.keys())
    features: List[List[int]] = []
    for t in texts:
        cues = dp(t)[2]
        features.append([int(cues.get(name, 0)) for name in cue_names])
    return np.array(features, dtype=np.float32), cue_names


def weak_labels_from_texts(texts: List[str]) -> np.ndarray:
    labels = []
    for t in texts:
        detected, _, _ = detect_patterns(t)
        labels.append([1 if c in detected else 0 for c in LABEL_COLUMNS])
    return np.array(labels, dtype=np.int32)


def load_from_db(feedback_filter: str | None) -> Tuple[List[str], np.ndarray]:
    pairs = fetch_texts_and_labels(feedback_filter)
    texts = [t for t, _ in pairs]
    y = []
    for _, labels in pairs:
        y.append([1 if c in labels else 0 for c in LABEL_COLUMNS])
    return texts, np.array(y, dtype=np.int32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline training with TF-IDF + cues")
    parser.add_argument("--csv", help="Path to CSV with column 'text' and optional label columns.")
    parser.add_argument("--text-column", default="text", help="Name of the text column (default: text)")
    parser.add_argument("--use-weak-labels", action="store_true", help="Use heuristic weak labels even if true labels exist")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio when true labels exist (default: 0.2)")
    parser.add_argument("--from-db", action="store_true", help="Train from SQLite DB (data/user_data.db)")
    parser.add_argument("--db-feedback", choices=["all", "correct", "incorrect"], default="all", help="Which DB feedback subset to use")
    parser.add_argument("--output", required=True, help="Path to save the trained model (joblib)")

    args = parser.parse_args()

    if args.from_db:
        feedback_filter = None if args.db_feedback == "all" else args.db_feedback
        texts, y = load_from_db(feedback_filter)
        if not texts:
            raise ValueError("No data in DB for training.")
        vectorizer = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), lowercase=True, min_df=1)
        X_tfidf = vectorizer.fit_transform(texts)
        X_cues, cue_names = compute_cues_for_texts(texts)
        X = sparse.hstack([X_tfidf, sparse.csr_matrix(X_cues)])
        clf = OneVsRestClassifier(LogisticRegression(max_iter=1000, solver="liblinear"))
        clf.fit(X, y)
    else:
        if not args.csv:
            raise ValueError("--csv is required when not using --from-db")
        df = pd.read_csv(args.csv)
        if args.text_column not in df.columns:
            raise ValueError(f"Text column '{args.text_column}' not found in CSV")
        texts: List[str] = df[args.text_column].astype(str).tolist()
        true_label_columns_present = all(col in df.columns for col in LABEL_COLUMNS)
        if true_label_columns_present and not args.use_weak_labels:
            y = df[LABEL_COLUMNS].astype(int).values
            X_train_texts, X_test_texts, y_train, y_test = train_test_split(texts, y, test_size=args.test_size, random_state=42)
            vectorizer = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), lowercase=True, min_df=1)
            X_train_tfidf = vectorizer.fit_transform(X_train_texts)
            X_test_tfidf = vectorizer.transform(X_test_texts)
            X_train_cues, cue_names = compute_cues_for_texts(X_train_texts)
            X_test_cues, _ = compute_cues_for_texts(X_test_texts)
            X_train = sparse.hstack([X_train_tfidf, sparse.csr_matrix(X_train_cues)])
            X_test = sparse.hstack([X_test_tfidf, sparse.csr_matrix(X_test_cues)])
            clf = OneVsRestClassifier(LogisticRegression(max_iter=1000, solver="liblinear"))
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            print(classification_report(y_test, y_pred, target_names=LABEL_COLUMNS, zero_division=0))
        else:
            y = weak_labels_from_texts(texts)
            vectorizer = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), lowercase=True, min_df=1)
            X_tfidf = vectorizer.fit_transform(texts)
            X_cues, cue_names = compute_cues_for_texts(texts)
            X = sparse.hstack([X_tfidf, sparse.csr_matrix(X_cues)])
            clf = OneVsRestClassifier(LogisticRegression(max_iter=1000, solver="liblinear"))
            clf.fit(X, y)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    artifact: Dict[str, Any] = {
        "vectorizer": vectorizer,
        "model": clf,
        "cue_names": cue_names,
        "categories": LABEL_COLUMNS,
    }
    joblib.dump(artifact, args.output)
    print(f"Saved model to {args.output}")


if __name__ == "__main__":
    main()
