"""Smoke and unit tests. Run: python -m unittest discover -s tests"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import CATEGORIES, generate
from src.extract import extract
from src.model import word_model
from src.risk import band, risk_score


class TestData(unittest.TestCase):
    def test_balanced_and_seeded(self):
        df = generate(n_per_category=20, seed=42)
        self.assertEqual(len(df), 20 * len(CATEGORIES))
        self.assertTrue((df["category"].value_counts() == 20).all())
        again = generate(n_per_category=20, seed=42)
        self.assertEqual(df["text"].tolist(), again["text"].tolist())


class TestExtract(unittest.TestCase):
    def test_values(self):
        found = extract(
            "Damages of £5,000 per day, capped at 15%, payable within "
            "7 days under PO-12345. Terminate immediately."
        )
        self.assertEqual(found.max_amount, 5000)
        self.assertEqual(found.max_pct, 15)
        self.assertEqual(found.min_days, 7)
        self.assertEqual(found.references, ["PO-12345"])
        self.assertIn("immediately", found.urgent_terms)


class TestRisk(unittest.TestCase):
    def test_penalty_scores_above_routine(self):
        penalty = {c: 0.02 for c in CATEGORIES}
        penalty["penalty_liability"] = 0.9
        routine = {c: 0.02 for c in CATEGORIES}
        routine["routine_admin"] = 0.9
        found = extract("Damages of £10,000 within 5 days.")
        high, reasons = risk_score(penalty, found)
        low, _ = risk_score(routine, extract("Please update the address."))
        self.assertGreater(high, low)
        self.assertTrue(reasons)
        self.assertIn("High", band(high))


class TestModel(unittest.TestCase):
    def test_learns_better_than_chance(self):
        df = generate(n_per_category=60, seed=1)
        model = word_model().fit(df["text"], df["category"])
        probabilities = model.predict_proba(
            ["Liquidated damages of £2,500 per day apply for late delivery."]
        )[0]
        classes = list(model.named_steps["clf"].classes_)
        self.assertEqual(classes[int(probabilities.argmax())], "penalty_liability")
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
