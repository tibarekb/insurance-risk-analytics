import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.data_loader import load_insurance_data
from src.eda_utils import summarize_portfolio


class PipelineTests(unittest.TestCase):
    def test_loader_and_signed_portfolio_totals(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.txt"
            path.write_text(
                "PolicyID|Province|TransactionMonth|TotalPremium|TotalClaims\n"
                "001| North |2025-01-01|100|50\n"
                "002|North|2025-01-01|50|-10\n"
                "003||2025-01-01||20\n"
                "004|South|2025-01-01|0|10\n",
                encoding="utf-8",
            )
            frame = load_insurance_data(path)
            self.assertEqual(frame.loc[0, "PolicyID"], "001")
            self.assertEqual(frame.loc[0, "Province"], "North")
            report = summarize_portfolio(frame)
            self.assertEqual(report["rows_with_complete_amounts"], 3)
            self.assertEqual(report["total_claims"], 50)
            self.assertAlmostEqual(report["loss_ratio_pct"], 100 / 3)
            self.assertIsNone(report["by_province"][1]["loss_ratio_pct"])

    def test_cli_writes_report_from_pipe_delimited_data(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "data.txt"
            report = Path(directory) / "reports" / "analysis.json"
            rows = ["PolicyID|Province|TransactionMonth|TotalPremium|TotalClaims|SumInsured|kilowatts"]
            for month in range(1, 7):
                for index in range(100):
                    province = "North" if index < 50 else "South"
                    claims = 500 if index % 5 == 0 else 0
                    rows.append(
                        f"{index + 1}|{province}|2025-{month:02d}-01|100|{claims}|"
                        f"{10000 + index * 3}|{80 + index % 20}"
                    )
            data.write_text("\n".join(rows) + "\n", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-m", "src", "--data", str(data), "--output", str(report)],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            payload = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(payload["portfolio"]["input_rows"], 600)
            self.assertEqual(payload["claim_rate_by_province"]["policies_analyzed"], 100)
            self.assertEqual(payload["claim_amount_model"]["status"], "ok")

    def test_missing_columns_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.txt"
            path.write_text("PolicyID|Province\n1|North\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing required columns.*TotalClaims"):
                load_insurance_data(path)
