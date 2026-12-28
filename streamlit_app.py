"""Interactive demo: supplier document risk triage.

Run: streamlit run streamlit_app.py
The model trains on the synthetic corpus at startup and is cached, so the
demo opens with a worked example already scored.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.model_selection import train_test_split

from src.data import DISPLAY, generate
from src.extract import extract
from src.model import document_contributions, word_model
from src.risk import band, risk_score

ROOT = Path(__file__).resolve().parent
TEAL = "#0f766e"
NAVY = "#173f5f"

EXAMPLES = {
    "Penalty clause": (
        "Following our review of the agreement, liquidated damages of "
        "£5,000 per day apply for late delivery of steel fixings, capped "
        "at 15% of the order value. Please confirm receipt of this notice "
        "in writing."
    ),
    "Delivery delay": (
        "Port congestion has held the shipment of chilled ingredients. "
        "Revised estimated arrival is 7 days behind schedule. Please quote "
        "the purchase order number in any reply."
    ),
    "Routine administration": (
        "Please update the delivery address for printed labels to the "
        "Leeds distribution centre on all future orders. All other clauses "
        "of the agreement remain unchanged."
    ),
    "Quality failure": (
        "The batch of electronic modules failed inspection at the "
        "Manchester hub, with a defect rate of 10%. Corrective action is "
        "required within 5 days."
    ),
}


@st.cache_resource
def load_model():
    df = generate(n_per_category=400, seed=42)
    train, test = train_test_split(
        df, test_size=0.25, random_state=42, stratify=df["category"]
    )
    model = word_model().fit(train["text"], train["category"])
    return model, test


@st.cache_data
def load_metrics() -> dict:
    path = ROOT / "outputs" / "metrics.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


st.set_page_config(page_title="Supplier Document Risk Triage",
                   layout="wide", page_icon=":page_facing_up:")
st.title("Supplier Document Risk Triage")
st.caption(
    "Explainable text classification for a procurement inbox. Synthetic "
    "documents only. Built by Samiur Rahman, Doctoral Researcher, "
    "University of Gloucestershire."
)

model, test = load_model()
metrics = load_metrics()
classes = list(model.named_steps["clf"].classes_)

if metrics:
    word = metrics["models"]["word_tfidf_logreg"]
    work = metrics["workload_assumptions"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test accuracy", f"{word['random_accuracy']:.1%}",
              help="Random stratified split, 600 documents")
    c2.metric("Held-out wording accuracy",
              f"{word['held_out_wording_accuracy']:.1%}",
              help="Entire wording families never seen in training")
    c3.metric("Auto-routed (confident, not high risk)", f"{work['auto_routed_share']:.1%}",
              help="Share above the confidence threshold")
    c4.metric("Manual hours per month", f"{work['manual_hours_per_month']:.0f}",
              help=f"Against {work['hours_if_all_manual']:.0f} if all manual, "
                   "under the stated assumptions")

tab_triage, tab_queue, tab_method = st.tabs(
    ["Triage a document", "Review queue", "Method and evidence"]
)

with tab_triage:
    choice = st.selectbox("Worked example", list(EXAMPLES))
    text = st.text_area("Supplier document text", EXAMPLES[choice], height=130)
    if text.strip():
        probabilities = model.predict_proba([text])[0]
        prob_dict = {c: float(p) for c, p in zip(classes, probabilities)}
        predicted = max(prob_dict, key=prob_dict.get)
        found = extract(text)
        score, reasons = risk_score(prob_dict, found)

        left, right = st.columns([3, 2])
        with left:
            st.subheader(f"Predicted category: {DISPLAY[predicted]}")
            prob_frame = pd.DataFrame(
                {
                    "Category": [DISPLAY[c] for c in classes],
                    "Probability": [prob_dict[c] for c in classes],
                }
            ).sort_values("Probability", ascending=True)
            fig = px.bar(prob_frame, x="Probability", y="Category",
                         orientation="h", color_discrete_sequence=[TEAL],
                         range_x=[0, 1])
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
            contributions = document_contributions(model, text, predicted)
            if contributions:
                st.markdown("**Words pushing towards this category**")
                contrib_frame = pd.DataFrame(
                    contributions, columns=["Term", "Contribution"]
                ).sort_values("Contribution")
                fig2 = px.bar(contrib_frame, x="Contribution", y="Term",
                              orientation="h",
                              color_discrete_sequence=[NAVY])
                fig2.update_layout(height=300,
                                   margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig2, use_container_width=True)
        with right:
            st.subheader(f"Risk score: {score:.0f} / 100")
            st.progress(min(1.0, score / 100))
            st.markdown(f"**{band(score)}**")
            st.markdown("**Why this score**")
            for reason in reasons:
                st.markdown(f"- {reason}")
            st.markdown("**Extracted values**")
            extracted_rows = [
                ("Amounts (GBP)", ", ".join(f"£{a:,.0f}" for a in found.amounts_gbp) or "none"),
                ("Percentages", ", ".join(f"{p:g}%" for p in found.percentages) or "none"),
                ("Day counts", ", ".join(str(d) for d in found.day_counts) or "none"),
                ("References", ", ".join(found.references) or "none"),
                ("Urgent wording", ", ".join(found.urgent_terms) or "none"),
            ]
            st.dataframe(pd.DataFrame(extracted_rows, columns=["Field", "Value"]),
                         hide_index=True, use_container_width=True)
            confidence = prob_dict[predicted]
            route = ("Auto-route to the category owner"
                     if confidence >= 0.70 and score < 65
                     else "Send to a human reviewer")
            st.info(f"Confidence {confidence:.1%}. Routing decision: {route}.")

with tab_queue:
    st.subheader("Test set queue, highest risk first")
    threshold = st.slider("Auto-route confidence threshold", 0.50, 0.99,
                          0.70, 0.01)
    predictions_path = ROOT / "outputs" / "test_predictions.csv"
    if predictions_path.exists() and metrics:
        queue = pd.read_csv(predictions_path)
        auto = (queue["confidence"] >= threshold) & (queue["risk_score"] < 65)
        q1, q2, q3 = st.columns(3)
        q1.metric("Auto-routed", f"{auto.mean():.1%}")
        q2.metric("Accuracy on auto-routed",
                  f"{queue.loc[auto, 'correct'].mean():.1%}" if auto.any() else "n/a")
        q3.metric("For human review", f"{int((~auto).sum())} documents")
        show = queue.head(30).copy()
        show["true_category"] = show["true_category"].map(DISPLAY)
        show["predicted_category"] = show["predicted_category"].map(DISPLAY)
        st.dataframe(
            show[["doc_id", "true_category", "predicted_category",
                  "confidence", "risk_score", "risk_band"]],
            hide_index=True, use_container_width=True,
        )
        curve = pd.DataFrame(metrics["triage_curve"])
        fig = px.line(
            curve, x="threshold",
            y=["auto_routed_share", "auto_routed_accuracy"],
            markers=True,
            labels={"value": "Share", "threshold": "Confidence threshold"},
            color_discrete_sequence=[NAVY, TEAL],
        )
        fig.update_layout(height=360, legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Run python main.py first to generate the queue outputs.")

with tab_method:
    st.subheader("How it works")
    st.markdown(
        "1. A synthetic corpus of 2,400 supplier documents covers six "
        "categories, written from 48 wording families with shared "
        "boilerplate and distractor sentences.\n"
        "2. Word TF-IDF (one and two word phrases) feeds logistic "
        "regression, so every prediction can be explained by word weights.\n"
        "3. Money, percentages, deadlines and references are extracted by "
        "checked rules, separately from the model.\n"
        "4. A published risk rule combines category probabilities with the "
        "extracted values. Every point carries a written reason.\n"
        "5. Documents below the confidence threshold go to a human. The "
        "threshold is a workload decision, not a model property."
    )
    if metrics:
        rows = []
        for name, values in metrics["models"].items():
            rows.append({"Model": name.replace("_", " "), **values})
        st.dataframe(pd.DataFrame(rows), hide_index=True,
                     use_container_width=True)
        st.markdown(
            f"Accuracy with a distractor sentence: "
            f"{metrics['accuracy_with_distractor']:.1%}. Without: "
            f"{metrics['accuracy_without_distractor']:.1%}. Expected "
            f"calibration error: {metrics['expected_calibration_error']:.3f}."
        )
        for figure, caption in [
            ("01_confusion_matrix.png", "Confusion matrix"),
            ("03_triage_tradeoff.png", "Triage trade-off"),
            ("04_calibration.png", "Confidence against accuracy"),
            ("05_top_terms.png", "Strongest words per category"),
        ]:
            path = ROOT / "figures" / figure
            if path.exists():
                st.image(str(path), caption=caption, use_container_width=True)
    st.markdown(
        "**Limits.** Synthetic wording is cleaner than a real inbox. The "
        "held-out wording result is the honest guide to a new supplier. "
        "Risk points are a triage rule, not legal advice, and high-risk "
        "documents always need a person."
    )
