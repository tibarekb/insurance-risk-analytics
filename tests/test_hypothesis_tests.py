import json
import unittest

import pandas as pd

from src.hypothesis_tests import analyze_claim_rates


class ClaimRateTests(unittest.TestCase):
    def test_counts_each_policy_once_and_excludes_ambiguous_provinces(self):
        data = pd.DataFrame(
            [
                ("a", "East", 0),
                ("a", " East ", "120"),
                ("b", "East", -10),
                ("c", "West", 30),
                ("c", "East", 0),
                ("d", "West", 0),
                ("e", "West", "error"),
                ("f", "West", float("inf")),
                (None, "West", 5),
                ("g", "  ", 5),
            ],
            columns=["PolicyID", "Province", "TotalClaims"],
        )

        result = analyze_claim_rates(data)

        self.assertEqual(result["policies_analyzed"], 3)
        self.assertEqual(result["rows_excluded_missing_or_invalid"], 4)
        self.assertEqual(result["policies_excluded_multiple_provinces"], 1)
        self.assertEqual(
            result["province_rates"],
            [
                {"province": "East", "policy_count": 2, "claiming_policies": 1, "claim_rate": 0.5},
                {"province": "West", "policy_count": 1, "claiming_policies": 0, "claim_rate": 0.0},
            ],
        )
        self.assertEqual(result["test"]["status"], "unavailable")
        self.assertNotIn("p_value", result["test"])
        json.dumps(result, allow_nan=False)

    def test_reports_global_test_and_effect_size_for_adequate_counts(self):
        records = [
            (f"{province}-{i}", province, 100 if i < claim_count else 0)
            for province, claim_count in [("East", 30), ("West", 10)]
            for i in range(40)
        ]
        data = pd.DataFrame(records, columns=["PolicyID", "Province", "TotalClaims"])

        test = analyze_claim_rates(data)["test"]

        self.assertEqual(test["status"], "available")
        self.assertEqual(test["degrees_of_freedom"], 1)
        self.assertAlmostEqual(test["statistic"], 20)
        self.assertAlmostEqual(test["cramers_v"], 0.5)
        self.assertLess(test["p_value"], 0.001)

    def test_rejects_missing_columns(self):
        with self.assertRaisesRegex(ValueError, "PolicyID, Province"):
            analyze_claim_rates(pd.DataFrame({"TotalClaims": []}))


if __name__ == "__main__":
    unittest.main()
