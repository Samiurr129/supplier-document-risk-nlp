"""Rule-based extraction of money, percentages, day counts and references.

Extraction is kept separate from classification on purpose. A reviewer can
check every extracted value against the text, which matters more in a
contract queue than squeezing out another point of model accuracy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MONEY = re.compile(r"£\s?([\d,]+(?:\.\d{1,2})?)")
PCT = re.compile(r"([\d]+(?:\.\d+)?)\s?%")
DAYS = re.compile(r"(\d+)\s*(?:calendar\s+|working\s+)?days?\b", re.IGNORECASE)
REF = re.compile(r"\bPO-\d{4,6}\b", re.IGNORECASE)
URGENT_WORDS = [
    "immediately", "urgent", "without further notice", "recall",
    "quarantined", "breach", "liquidation", "administration", "suspend",
]


@dataclass
class Extracted:
    amounts_gbp: list[float] = field(default_factory=list)
    percentages: list[float] = field(default_factory=list)
    day_counts: list[int] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    urgent_terms: list[str] = field(default_factory=list)

    @property
    def max_amount(self) -> float:
        return max(self.amounts_gbp, default=0.0)

    @property
    def max_pct(self) -> float:
        return max(self.percentages, default=0.0)

    @property
    def min_days(self) -> int | None:
        return min(self.day_counts) if self.day_counts else None


def extract(text: str) -> Extracted:
    lowered = text.lower()
    return Extracted(
        amounts_gbp=[float(m.replace(",", "")) for m in MONEY.findall(text)],
        percentages=[float(m) for m in PCT.findall(text)],
        day_counts=[int(m) for m in DAYS.findall(text)],
        references=[m.upper() for m in REF.findall(text)],
        urgent_terms=[w for w in URGENT_WORDS if w in lowered],
    )
