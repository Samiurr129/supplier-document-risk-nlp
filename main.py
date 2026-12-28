"""Train, evaluate and chart the supplier document risk triage models.

Run: python main.py
Writes outputs/metrics.json, outputs/test_predictions.csv,
outputs/per_class.csv and figures/*.png. Seed 42 throughout.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split

from src.data import CATEGORIES, DISPLAY, generate
from src.extract import extract
from src.model import (
    confidence_table,
    evaluate,
    expected_calibration_error,
    per_class_table,
    top_terms,
    triage_curve,
    word_char_model,
    word_model,
)
from src.risk import band, risk_score

ROOT = Path(__file__).resolve().parent
TEAL = "#0f766e"
NAVY = "#173f5f"
AMBER = "#d97706"
GREY = "#64748b"
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.titlesize": 12})


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote figures/" + name)


def main() -> None:
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    df = generate(n_per_category=400, seed=42)
    df.to_csv(ROOT / "outputs" / "synthetic_corpus.csv", index=False)

    train, test = train_test_split(
        df, test_size=0.25, random_state=42, stratify=df["category"]
    )
    # Held-out wording families: templates 6 and 7 of every category.
    held_mask = df["template_family"].str.endswith((":6", ":7"))
    group_train, group_test = df[~held_mask], df[held_mask]

    models = {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "word_tfidf_logreg": word_model(),
        "word_char_tfidf_logreg": word_char_model(),
    }
    results: dict = {
        "seed": 42,
        "documents": int(len(df)),
        "categories": CATEGORIES,
        "random_split": {"train": int(len(train)), "test": int(len(test))},
        "held_out_wording_split": {
            "train": int(len(group_train)), "test": int(len(group_test))
        },
        "models": {},
    }
    fitted = {}
    for name, model in models.items():
        random_res = evaluate(model, train["text"], train["category"],
                              test["text"], test["category"])
        group_model = (
            DummyClassifier(strategy="most_frequent") if name == "majority_baseline"
            else (word_model() if name == "word_tfidf_logreg" else word_char_model())
        )
        group_res = evaluate(group_model, group_train["text"], group_train["category"],
                             group_test["text"], group_test["category"])
        results["models"][name] = {
            "random_accuracy": round(random_res["accuracy"], 4),
            "random_macro_f1": round(random_res["macro_f1"], 4),
            "held_out_wording_accuracy": round(group_res["accuracy"], 4),
            "held_out_wording_macro_f1": round(group_res["macro_f1"], 4),
        }
        fitted[name] = model
        print(name, results["models"][name])

    # The word model is the explainable production candidate.
    model = fitted["word_tfidf_logreg"]
    probabilities = model.predict_proba(test["text"])
    classes = list(model.named_steps["clf"].classes_)
    predicted = np.array(classes)[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)

    per_class = per_class_table(test["category"], predicted, CATEGORIES)
    per_class.to_csv(ROOT / "outputs" / "per_class.csv", index=False)
    results["per_class"] = per_class.round(4).to_dict("records")

    conf_table = confidence_table(test["category"].to_numpy(), probabilities, classes)
    conf_table.to_csv(ROOT / "outputs" / "confidence_bins.csv", index=False)
    results["confidence_bins"] = conf_table.round(4).to_dict("records")
    results["expected_calibration_error"] = round(
        expected_calibration_error(conf_table), 4
    )

    curve = triage_curve(
        test["category"].to_numpy(), probabilities, classes,
        np.array([0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99]),
    )
    curve.to_csv(ROOT / "outputs" / "triage_curve.csv", index=False)
    results["triage_curve"] = curve.round(4).to_dict("records")

    # Distractor slice: does a sentence from another category hurt?
    correct = predicted == test["category"].to_numpy()
    results["accuracy_with_distractor"] = round(
        float(correct[test["has_distractor"].to_numpy()].mean()), 4
    )
    results["accuracy_without_distractor"] = round(
        float(correct[~test["has_distractor"].to_numpy()].mean()), 4
    )

    # Workload simulation under stated assumptions.
    chosen = curve.iloc[(curve["threshold"] - 0.70).abs().argmin()]
    minutes_per_doc = 6.0
    docs_per_month = 1200
    manual_docs = docs_per_month * float(chosen["manual_share"])
    results["workload_assumptions"] = {
        "documents_per_month": docs_per_month,
        "manual_minutes_per_document": minutes_per_doc,
        "threshold": float(chosen["threshold"]),
        "auto_routed_share": round(float(chosen["auto_routed_share"]), 4),
        "auto_routed_accuracy": round(float(chosen["auto_routed_accuracy"]), 4),
        "manual_documents_per_month": round(manual_docs, 1),
        "manual_hours_per_month": round(manual_docs * minutes_per_doc / 60, 1),
        "hours_if_all_manual": docs_per_month * minutes_per_doc / 60,
    }

    # Test predictions with risk scores for the app and audit.
    rows = []
    for (_, row), probs, pred, conf in zip(
        test.iterrows(), probabilities, predicted, confidence
    ):
        prob_dict = {c: float(p) for c, p in zip(classes, probs)}
        score, _ = risk_score(prob_dict, extract(row["text"]))
        rows.append(
            {
                "doc_id": row["doc_id"],
                "text": row["text"],
                "true_category": row["category"],
                "predicted_category": pred,
                "confidence": round(float(conf), 4),
                "correct": bool(pred == row["category"]),
                "risk_score": round(score, 1),
                "risk_band": band(score),
            }
        )
    predictions = pd.DataFrame(rows).sort_values("risk_score", ascending=False)
    predictions.to_csv(ROOT / "outputs" / "test_predictions.csv", index=False)
    results["risk_band_counts"] = predictions["risk_band"].value_counts().to_dict()
    # Effective routing: confident AND not high risk. High-risk documents
    # always see a person, however confident the classifier is.
    effective_auto = (predictions["confidence"] >= 0.70) & (predictions["risk_score"] < 65)
    results["effective_routing"] = {
        "rule": "confidence >= 0.70 and risk score < 65",
        "auto_routed_share": round(float(effective_auto.mean()), 4),
        "auto_routed_accuracy": round(
            float(predictions.loc[effective_auto, "correct"].mean()), 4
        ),
        "human_review_share": round(float(1 - effective_auto.mean()), 4),
        "high_risk_sent_to_human": int(
            ((predictions["risk_score"] >= 65) & ~effective_auto).sum()
        ),
    }
    manual_docs = docs_per_month * float(1 - effective_auto.mean())
    results["workload_assumptions"].update(
        {
            "auto_routed_share": round(float(effective_auto.mean()), 4),
            "auto_routed_accuracy": results["effective_routing"]["auto_routed_accuracy"],
            "manual_documents_per_month": round(manual_docs, 1),
            "manual_hours_per_month": round(manual_docs * minutes_per_doc / 60, 1),
        }
    )
    results["top_terms"] = {
        cat: [(term, round(w, 3)) for term, w in top_terms(model, cat, 6)]
        for cat in CATEGORIES
    }

    with open(ROOT / "outputs" / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print("wrote outputs/metrics.json")

    # Figures.
    names = [DISPLAY[c].replace(" ", "\n") for c in CATEGORIES]
    cm = confusion_matrix(test["category"], predicted, labels=CATEGORIES)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(
        ax=ax, cmap="Greens", colorbar=False, xticks_rotation=30
    )
    ax.set_title("Confusion matrix, random split test set (600 documents)")
    save(fig, "01_confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(9, 4.6))
    colours = [TEAL if v >= 0.9 else AMBER if v >= 0.8 else "#b91c1c"
               for v in per_class["f1"]]
    ax.barh([DISPLAY[c] for c in per_class["category"]], per_class["f1"],
            color=colours)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("F1 score")
    ax.set_title("Per-category F1, word TF-IDF logistic regression")
    for i, v in enumerate(per_class["f1"]):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center")
    ax.invert_yaxis()
    save(fig, "02_per_class_f1.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(curve["threshold"], curve["auto_routed_share"] * 100,
            marker="o", color=NAVY, label="Auto-routed share")
    ax.plot(curve["threshold"], curve["auto_routed_accuracy"] * 100,
            marker="s", color=TEAL, label="Accuracy on auto-routed")
    ax.axvline(0.70, color=AMBER, linestyle="--", label="Chosen threshold 0.70")
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("Percent")
    ax.set_title("Triage trade-off: coverage against accuracy")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    save(fig, "03_triage_tradeoff.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(conf_table))
    ax.bar(x - 0.2, conf_table["mean_confidence"] * 100, width=0.4,
           color=GREY, label="Mean confidence")
    ax.bar(x + 0.2, conf_table["accuracy"] * 100, width=0.4,
           color=TEAL, label="Actual accuracy")
    ax.set_xticks(x, conf_table["confidence_bin"])
    ax.set_ylabel("Percent")
    ax.set_title("Confidence against accuracy by bin")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    save(fig, "04_calibration.png")

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
    for ax, cat in zip(axes.flat, CATEGORIES):
        terms = top_terms(model, cat, 6)[::-1]
        ax.barh([t for t, _ in terms], [w for _, w in terms], color=NAVY)
        ax.set_title(DISPLAY[cat], fontsize=10)
        ax.tick_params(labelsize=8)
    fig.suptitle("Strongest word features per category (logistic coefficients)")
    save(fig, "05_top_terms.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.hist(predictions["risk_score"], bins=24, color=TEAL, edgecolor="white")
    for xline, label in [(20, "Low 20"), (40, "Medium 40"), (65, "High 65")]:
        ax.axvline(xline, color=AMBER, linestyle="--")
        ax.text(xline + 0.7, ax.get_ylim()[1] * 0.92, label, rotation=90,
                va="top", fontsize=8)
    ax.set_xlabel("Risk score (0 to 100 rule)")
    ax.set_ylabel("Test documents")
    ax.set_title("Risk score distribution on the test set")
    save(fig, "06_risk_distribution.png")

    print(json.dumps(results["workload_assumptions"], indent=2))


if __name__ == "__main__":
    main()
