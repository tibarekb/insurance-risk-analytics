"""Run the insurance analyses and write an aggregate JSON report."""

import argparse
import json
from pathlib import Path

from .data_loader import load_insurance_data
from .eda_utils import summarize_portfolio
from .hypothesis_tests import analyze_claim_rates
from .modeling import evaluate_claims_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/MachineLearningRating_v3.txt"))
    parser.add_argument("--output", type=Path, default=Path("reports/analysis.json"))
    args = parser.parse_args()

    if args.data.resolve() == args.output.resolve():
        parser.error("--output must be different from the input dataset")

    try:
        frame = load_insurance_data(args.data)
        report = {
            "portfolio": summarize_portfolio(frame),
            "claim_rate_by_province": analyze_claim_rates(frame),
            "claim_amount_model": evaluate_claims_model(frame),
        }
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Analysis failed: {error}\n")
    print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
