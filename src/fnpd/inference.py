import os
import sys
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np

# Ensure src available if used standalone
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from fnpd.detector import analyze_text


def heuristic_analyze(text: str) -> Dict[str, Any]:
    return analyze_text(text)


def load_model(path: str) -> Dict[str, Any]:
    return joblib.load(path)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def model_analyze(text: str, artifact: Dict[str, Any]) -> Dict[str, Any]:
    vectorizer = artifact["vectorizer"]
    clf = artifact["model"]
    cue_names: List[str] = artifact.get("cue_names", [])
    categories: List[str] = artifact.get("categories", [])

    from fnpd.detector import detect_patterns

    tfidf = vectorizer.transform([text])
    cues = detect_patterns(text)[2]
    cue_vec = [[int(cues.get(name, 0)) for name in cue_names]] if cue_names else [[0] * 0]

    # Build sparse hstack without importing scipy at module top
    from scipy import sparse

    X = sparse.hstack([tfidf, sparse.csr_matrix(cue_vec)])

    proba_vec = None
    try:
        proba = clf.predict_proba(X)
        # OneVsRest returns list of arrays; unify to 2D
        if isinstance(proba, list):
            # Each element is (n_samples, 2) for binary; take positive class prob
            pos = [p[:, 1] if p.ndim == 2 and p.shape[1] == 2 else p.ravel() for p in proba]
            proba_vec = np.vstack(pos).T  # shape (n_samples, n_classes)
        else:
            proba_vec = proba  # type: ignore
    except Exception:
        try:
            scores = clf.decision_function(X)
            if isinstance(scores, list):
                scores = np.vstack(scores).T
            proba_vec = _sigmoid(np.array(scores))
        except Exception:
            pred = clf.predict(X)
            if hasattr(pred, "toarray"):
                pred = pred.toarray()
            proba_vec = np.array(pred, dtype=float)

    pred = clf.predict(X)
    if hasattr(pred, "toarray"):
        pred = pred.toarray()
    pred = np.array(pred)[0].tolist()

    proba_row = proba_vec[0].tolist() if proba_vec is not None else [float(v) for v in pred]

    labels = [categories[i] for i, v in enumerate(pred) if int(v) == 1]
    base = analyze_text(text)
    base["labels"] = sorted(set(base.get("labels", []) + labels))
    base["model_proba"] = {categories[i]: float(proba_row[i]) for i in range(len(categories))}
    base["model_scores"] = base["model_proba"]
    base["model_used"] = "ml"
    return base
