"""Transparent risk scoring for the triage queue.

The score is a published rule, not a second black box. Category
probabilities set the base, extracted values add points, and every point
is returned with a reason a reviewer can dispute.
"""

from __future__ import annotations

from .extract import Extracted

# Base points if the model were certain of the category.
BASE = {
    "penalty_liability": 55.0,
    "termination": 50.0,
    "quality_compliance": 42.0,
    "delivery_delay": 30.0,
    "payment_terms": 18.0,
    "routine_admin": 4.0,
}


def risk_score(probabilities: dict[str, float], found: Extracted) -> tuple[float, list[str]]:
    """Return a 0 to 100 score and the reasons behind it."""
    reasons: list[str] = []
    score = sum(BASE[cat] * p for cat, p in probabilities.items())
    top = max(probabilities, key=probabilities.get)
    reasons.append(
        f"Category mix gives a base of {score:.0f} points, led by {top.replace('_', ' ')}."
    )
    if found.max_amount >= 10000:
        score += 18
        reasons.append(f"Largest amount mentioned is £{found.max_amount:,.0f}, adding 18 points.")
    elif found.max_amount >= 2500:
        score += 10
        reasons.append(f"Largest amount mentioned is £{found.max_amount:,.0f}, adding 10 points.")
    elif found.max_amount > 0:
        score += 4
        reasons.append(f"An amount of £{found.max_amount:,.0f} is mentioned, adding 4 points.")
    if found.max_pct >= 10:
        score += 12
        reasons.append(f"A percentage of {found.max_pct:g}% is mentioned, adding 12 points.")
    elif found.max_pct >= 5:
        score += 7
        reasons.append(f"A percentage of {found.max_pct:g}% is mentioned, adding 7 points.")
    if found.min_days is not None and found.min_days <= 7:
        score += 10
        reasons.append(f"The shortest deadline is {found.min_days} days, adding 10 points.")
    elif found.min_days is not None and found.min_days <= 14:
        score += 5
        reasons.append(f"The shortest deadline is {found.min_days} days, adding 5 points.")
    if found.urgent_terms:
        add = min(15, 5 * len(found.urgent_terms))
        score += add
        reasons.append(
            "Urgent wording found (" + ", ".join(found.urgent_terms) + f"), adding {add} points."
        )
    return float(min(100.0, score)), reasons


def band(score: float) -> str:
    if score >= 65:
        return "High: senior reviewer today"
    if score >= 40:
        return "Medium: reviewer this week"
    if score >= 20:
        return "Low: standard queue"
    return "Routine: auto-file candidate"
