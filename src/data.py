"""Synthetic supplier document generator.

Every document is invented. No real supplier, contract or person is
represented. The generator is deliberately awkward: documents share
boilerplate, about one in five carries a distractor sentence from a
different category, and each category is written from eight distinct
template families so that whole wording families can be held out when
testing generalisation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = [
    "payment_terms",
    "delivery_delay",
    "penalty_liability",
    "termination",
    "quality_compliance",
    "routine_admin",
]

DISPLAY = {
    "payment_terms": "Payment terms",
    "delivery_delay": "Delivery delay",
    "penalty_liability": "Penalty and liability",
    "termination": "Termination",
    "quality_compliance": "Quality and compliance",
    "routine_admin": "Routine administration",
}

SUPPLIERS = [
    "the carrier", "the packaging supplier", "the components vendor",
    "the warehouse operator", "the freight forwarder", "the pallet supplier",
    "the cold chain provider", "the print supplier", "the parts distributor",
    "the courier partner",
]
GOODS = [
    "palletised cartons", "steel fixings", "chilled ingredients",
    "printed labels", "electronic modules", "timber pallets",
    "cleaning chemicals", "spare bearings", "frozen produce", "paper reels",
]
PLACES = [
    "the Bradford depot", "the Leeds distribution centre",
    "the Manchester hub", "the Wakefield warehouse", "the Hull terminal",
    "the Sheffield site",
]
OPENERS = [
    "Following our review of the agreement,",
    "As discussed with your account team,",
    "Further to the schedule signed last quarter,",
    "For the avoidance of doubt,",
    "With effect from the next order cycle,",
    "Under the current framework,",
]
BOILERPLATE = [
    "Please confirm receipt of this notice in writing.",
    "All other clauses of the agreement remain unchanged.",
    "Queries should be directed to the procurement team.",
    "This notice forms part of the contract record.",
    "Please quote the purchase order number in any reply.",
]

# Short operational sentences shared across wording families, as real
# documents from one category tend to reuse the same working vocabulary.
CONTEXT = {
    "payment_terms": [
        "The finance team will process this in the next payment run.",
        "Please ensure the invoice matches the agreed price.",
        "Remittance queries should quote the supplier account number.",
        "Payment will be made by bank transfer as usual.",
    ],
    "delivery_delay": [
        "Please advise a revised delivery date as soon as possible.",
        "The delayed load affects stock cover at the depot.",
        "Transport planning has been updated for the late arrival.",
        "We will rebook the delivery slot once timings are confirmed.",
    ],
    "penalty_liability": [
        "The service credit will be deducted from the next invoice.",
        "Liability under this clause is subject to the agreed cap.",
        "Damages are calculated from the date of breach.",
        "Please confirm acceptance of the penalty amount.",
    ],
    "termination": [
        "Supply during the notice period must continue as agreed.",
        "Exit arrangements will be confirmed in a separate letter.",
        "The termination date will be recorded on the contract register.",
        "No new orders will be placed after the notice expires.",
    ],
    "quality_compliance": [
        "The quality team will review the corrective action evidence.",
        "Defective stock must be segregated and clearly labelled.",
        "Compliance evidence should be uploaded to the supplier portal.",
        "A follow-up inspection will be arranged next week.",
    ],
    "routine_admin": [
        "Please update your records accordingly.",
        "This is for information only and needs no action.",
        "The updated contact list is attached for reference.",
        "Administration will file this with the contract record.",
    ],
}

# Each template is one wording family. Slots: {supplier} {goods} {place}
# {days} {amount} {pct} {ref}
TEMPLATES: dict[str, list[str]] = {
    "payment_terms": [
        "{opener} invoices from {supplier} will be settled {days} days after the invoice date, provided the delivery note matches {ref}.",
        "Payment for {goods} is due within {days} days of receipt of a correct invoice. Early settlement attracts a {pct}% discount.",
        "{supplier} has moved to {days} day payment terms. Remittance advice will be issued on the payment run date.",
        "We will pay the outstanding balance of £{amount} in two instalments, the first within {days} days.",
        "Invoice queries must be raised within {days} days, otherwise the invoice is deemed accepted for payment in full.",
        "{opener} the payment schedule for {goods} changes to monthly in arrears, with a {pct}% prompt payment rebate.",
        "Credit and payment terms are extended to {days} days for orders above £{amount}, subject to credit insurance approval of each invoice.",
        "Please reissue the invoice for {ref} with the correct purchase order number so payment can be released within {days} days.",
    ],
    "delivery_delay": [
        "{opener} the consignment of {goods} due at {place} is delayed by {days} days owing to a vehicle shortage.",
        "The delivery window for {ref} has slipped. {supplier} now expects arrival {days} days later than the booked slot.",
        "Port congestion has held the shipment of {goods}. Revised estimated arrival is {days} days behind schedule.",
        "We regret that {supplier} cannot meet the agreed delivery date and proposes a revised date {days} days later.",
        "The load for {place} missed its ferry crossing. Recovery transport is booked, adding {days} days to transit.",
        "{opener} delivery lead times for {goods} extend by {days} days while the production line is retooled, delaying arrival.",
        "Driver availability means the collection from {place} moves by {days} days. Please rebook the loading bay.",
        "A warehouse systems outage at {supplier} has paused despatch of {goods}, so delivery is delayed by {days} days.",
    ],
    "penalty_liability": [
        "{opener} liquidated damages of £{amount} per day apply for late delivery of {goods}, capped at {pct}% of the order value.",
        "{supplier} accepts liability for losses arising from defective {goods} up to £{amount} per incident.",
        "Failure to meet the service level in {ref} triggers a service credit of {pct}% of the monthly charge.",
        "The indemnity in clause 14 covers third party claims up to £{amount}. Insurance certificates must be provided annually.",
        "{opener} a penalty of £{amount} is payable if the delivery slot at {place} is missed without notice.",
        "Where {supplier} is in breach, the buyer may recover reasonable costs, subject to the liability cap of {pct}% of annual spend.",
        "Demurrage penalty charges of £{amount} per day apply while containers wait at {place} beyond the free period, and liability rests with {supplier}.",
        "Repeated failure against the service level in {ref} entitles the buyer to damages and a penalty of £{amount}.",
    ],
    "termination": [
        "{opener} either party may terminate the agreement for {goods} by giving {days} days written notice.",
        "We give notice to end the contract with {supplier} with effect from {days} days after this letter.",
        "The framework agreement {ref} will not be renewed. Supply continues during the {days} day notice period.",
        "{supplier} may suspend or terminate supply immediately if invoices remain unpaid beyond {days} days.",
        "{opener} the agreement terminates automatically if either party enters administration or liquidation.",
        "Termination for convenience requires {days} days notice and payment for {goods} already in production.",
        "Following the review, notice of termination is given for deliveries to {place}. The contract ends in {days} days and exit assistance is requested.",
        "If the breach is not remedied within {days} days, the buyer may terminate {ref} without further notice.",
    ],
    "quality_compliance": [
        "{opener} the batch of {goods} failed inspection at {place}, with a defect rate of {pct}%. Corrective action is required.",
        "{supplier} must provide certificates of conformity for every delivery of {goods} under {ref}.",
        "An audit found traceability gaps in the supply of {goods}. A corrective action plan is due within {days} days.",
        "Temperature records for the chilled load breached the agreed range. The consignment is quarantined pending quality review.",
        "{opener} all {goods} must meet the updated safety standard, with test evidence supplied before despatch.",
        "Customer complaints about damaged {goods} rose by {pct}%. Packaging specification must be reviewed with {supplier}.",
        "The quality recall notice for {ref} requires {supplier} to identify defective batches within {days} days for compliance review.",
        "Quality compliance checks at {place} found labelling defects on {pct}% of sampled {goods}. Relabelling and reinspection are required before acceptance.",
    ],
    "routine_admin": [
        "{opener} please update the delivery address for {goods} to {place} on all future orders.",
        "The account manager for {supplier} changes next month. Contact details for {ref} are enclosed.",
        "Please confirm the opening hours at {place} over the bank holiday period for booking deliveries.",
        "{opener} purchase orders for {goods} should now quote cost centre {ref} and the revised commodity code.",
        "A reminder that visitor passes are required at {place}. Drivers should bring photographic identification.",
        "The monthly performance meeting with {supplier} moves to the first Tuesday. Agenda papers follow.",
        "Please send an updated price list for {goods} for our records and confirm the catalogue codes remain unchanged.",
        "{opener} the goods-in team at {place} will run a routine stock count in {days} days. Please update your records; normal deliveries continue.",
    ],
}


def generate(n_per_category: int = 400, seed: int = 42) -> pd.DataFrame:
    """Generate a balanced synthetic corpus with known labels."""
    rng = np.random.default_rng(seed)
    rows = []
    for category in CATEGORIES:
        templates = TEMPLATES[category]
        for i in range(n_per_category):
            t_idx = int(rng.integers(0, len(templates)))
            days = int(rng.choice([2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 90]))
            amount = int(rng.choice([250, 500, 750, 1000, 2500, 5000, 10000, 25000, 50000]))
            pct = float(rng.choice([0.5, 1, 2, 2.5, 5, 7.5, 10, 15, 20]))
            slots = dict(
                opener=str(rng.choice(OPENERS)),
                supplier=str(rng.choice(SUPPLIERS)),
                goods=str(rng.choice(GOODS)),
                place=str(rng.choice(PLACES)),
                days=days,
                amount=f"{amount:,}",
                pct=f"{pct:g}",
                ref=f"PO-{int(rng.integers(10000, 99999))}",
            )
            text = templates[t_idx].format(**slots)
            # Distractor sentence from another category in about 20% of cases.
            has_distractor = bool(rng.random() < 0.20)
            if has_distractor:
                other = str(rng.choice([c for c in CATEGORIES if c != category]))
                other_template = str(rng.choice(TEMPLATES[other]))
                text = text + " " + other_template.format(**slots)
            if rng.random() < 0.60:
                text = text + " " + str(rng.choice(CONTEXT[category]))
            if rng.random() < 0.55:
                text = text + " " + str(rng.choice(BOILERPLATE))
            rows.append(
                {
                    "doc_id": f"{category[:4].upper()}-{i:04d}",
                    "text": text,
                    "category": category,
                    "template_family": f"{category}:{t_idx}",
                    "days": days,
                    "amount_gbp": amount,
                    "pct": pct,
                    "has_distractor": has_distractor,
                }
            )
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df
