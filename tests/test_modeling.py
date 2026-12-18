import json
import unittest

import pandas as pd

from src.modeling import evaluate_claims_model


class ClaimsModelTests(unittest.TestCase):
    def test_latest_full_month_is_held_out_and_leakage_columns_are_excluded(self):
        rows = []
        for month in range(1, 6):
            for index in range(40):
                claim = index * 10 if index % 5 == 0 else 0
                rows.append({
                    "TransactionMonth": f"2024-{month:02d}-01 00:00:00",
                    "TotalClaims": claim + (1_000 if month == 5 else 0),
                    "SumInsured": index * 10_000,
                    "TotalPremium": claim,
                    "PolicyID": index,
                })
        frame = pd.DataFrame(rows).sample(frac=1, random_state=0)

        report = evaluate_claims_model(frame)

        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["train_end_month"], "2024-04")
        self.assertEqual(report["holdout_start_month"], "2024-05")
        self.assertEqual(report["holdout_rows"], 40)
        self.assertEqual(report["features"], ["SumInsured"])
        self.assertEqual(report["training_mean_baseline"]["mean_predicted_claim"], 35.0)
        self.assertEqual(report["holdout_mean_claim"], 1035.0)
        self.assertIn("mae", report["poisson_gradient_boosting"])
        json.dumps(report, allow_nan=False)

    def test_excludes_invalid_rows_and_handles_no_positive_training_claims(self):
        frame = pd.DataFrame({
            "TransactionMonth": ["2024-01", "2024-02", "2024-02", "2024-02", "bad"],
            "TotalClaims": [0, 0, -100, "bad", 1],
            "Cylinders": [1, 2, 2, 2, 3],
        })

        report = evaluate_claims_model(frame)

        self.assertEqual(report["status"], "baseline_only")
        self.assertEqual(report["excluded_invalid_months"], 1)
        self.assertEqual(report["excluded_invalid_claim_amounts"], 1)
        self.assertEqual(report["excluded_negative_claim_adjustments"], 1)
        self.assertIsNone(report["training_mean_baseline"]["mae_on_positive_claims"])

    def test_does_not_split_a_single_month(self):
        frame = pd.DataFrame({
            "TransactionMonth": ["2024-01-01", "2024-01-20"],
            "TotalClaims": [0, 250],
        })

        self.assertEqual(evaluate_claims_model(frame)["status"], "insufficient_data")
