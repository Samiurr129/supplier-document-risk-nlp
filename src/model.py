"""Classification models and honest evaluation.

Three models are compared on the same split: a majority baseline, word
TF-IDF with logistic regression, and a union of word and character
n-grams with logistic regression. Evaluation is done twice: on a random
stratified split, and on held-out template families, where entire wording
families never appear in training. The second number is the one that
resembles a new supplier writing in a new way.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline


def word_model() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                      min_df=2, lowercase=True)),
            ("clf", LogisticRegression(C=6.0, max_iter=2000, random_state=42)),
        ]
    )


def word_char_model() -> Pipeline:
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                     min_df=2, lowercase=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                     sublinear_tf=True, min_df=3, lowercase=True)),
        ]
    )
    return Pipeline(
        [("features", features),
         ("clf", LogisticRegression(C=6.0, max_iter=2000, random_state=42))]
    )


def evaluate(model, x_train, y_train, x_test, y_test) -> dict:
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro")),
        "predictions": pred,
    }


def per_class_table(y_true, y_pred, labels: list[str]) -> pd.DataFrame:
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    rows = []
    for label in labels:
        r = report[label]
        rows.append(
            {
                "category": label,
                "precision": r["precision"],
                "recall": r["recall"],
                "f1": r["f1-score"],
                "support": int(r["support"]),
            }
        )
    return pd.DataFrame(rows)


def confidence_table(y_true: np.ndarray, probabilities: np.ndarray,
                     classes: list[str]) -> pd.DataFrame:
    """Accuracy inside confidence bins, for a calibration check."""
    confidence = probabilities.max(axis=1)
    predicted = np.array(classes)[probabilities.argmax(axis=1)]
    correct = (predicted == np.asarray(y_true)).astype(float)
    bins = [0.0, 0.5, 0.7, 0.85, 0.95, 1.0001]
    labels = ["under 50%", "50 to 70%", "70 to 85%", "85 to 95%", "95% and over"]
    rows = []
    for lo, hi, label in zip(bins[:-1], bins[1:], labels):
        mask = (confidence >= lo) & (confidence < hi)
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "confidence_bin": label,
                "documents": int(mask.sum()),
                "mean_confidence": float(confidence[mask].mean()),
                "accuracy": float(correct[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(table: pd.DataFrame) -> float:
    total = table["documents"].sum()
    return float(
        (table["documents"] / total
         * (table["mean_confidence"] - table["accuracy"]).abs()).sum()
    )


def triage_curve(y_true: np.ndarray, probabilities: np.ndarray,
                 classes: list[str], thresholds: np.ndarray) -> pd.DataFrame:
    """Coverage and accuracy if only confident documents auto-route."""
    confidence = probabilities.max(axis=1)
    predicted = np.array(classes)[probabilities.argmax(axis=1)]
    correct = predicted == np.asarray(y_true)
    rows = []
    for threshold in thresholds:
        mask = confidence >= threshold
        rows.append(
            {
                "threshold": float(threshold),
                "auto_routed_share": float(mask.mean()),
                "auto_routed_accuracy": float(correct[mask].mean()) if mask.any() else np.nan,
                "manual_share": float(1 - mask.mean()),
            }
        )
    return pd.DataFrame(rows)


def top_terms(model: Pipeline, category: str, n: int = 8) -> list[tuple[str, float]]:
    """Strongest word features for one category in the word model."""
    vectorizer = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    terms = np.array(vectorizer.get_feature_names_out())
    idx = list(clf.classes_).index(category)
    weights = clf.coef_[idx]
    order = np.argsort(weights)[::-1][:n]
    return [(str(terms[i]), float(weights[i])) for i in order]


def document_contributions(model: Pipeline, text: str,
                           category: str, n: int = 8) -> list[tuple[str, float]]:
    """Per-document explanation: TF-IDF value times coefficient."""
    vectorizer = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    terms = np.array(vectorizer.get_feature_names_out())
    idx = list(clf.classes_).index(category)
    row = vectorizer.transform([text]).toarray()[0]
    contributions = row * clf.coef_[idx]
    order = np.argsort(contributions)[::-1]
    out = []
    for i in order:
        if contributions[i] <= 0 or len(out) >= n:
            break
        out.append((str(terms[i]), float(contributions[i])))
    return out
