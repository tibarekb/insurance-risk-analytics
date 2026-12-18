"""Public insurance analytics demo using reproducible synthetic records."""

from functools import lru_cache

import numpy as np
import pandas as pd
from flask import Flask, render_template, request

from src.eda_utils import summarize_portfolio
from src.hypothesis_tests import analyze_claim_rates
from src.modeling import evaluate_claims_model

app = Flask(__name__)

GITHUB_URL = "https://github.com/tibarekb/insurance-risk-analytics"
SCENARIOS = {
    "balanced": {
        "label": "Balanced portfolio",
        "description": "Claim probabilities are similar across the three synthetic provinces.",
        "frequency": (0.10, 0.10, 0.10),
        "severity_multiplier": 1.0,
    },
    "regional": {
        "label": "Regional variation",
        "description": "Claim probability rises across provinces while claim severity stays comparable.",
        "frequency": (0.05, 0.12, 0.24),
        "severity_multiplier": 1.0,
    },
    "costly": {
        "label": "Higher claim costs",
        "description": "The same claims occur as in the balanced scenario, with higher claim amounts.",
        "frequency": (0.10, 0.10, 0.10),
        "severity_multiplier": 1.65,
    },
}


def synthetic_portfolio(scenario: dict) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    provinces = np.repeat(["North", "Central", "South"], 70)
    policies = len(provinces)
    months = pd.date_range("2025-01-01", periods=8, freq="MS")
    months_per_policy = len(months)
    records = policies * months_per_policy
    insured = np.repeat(rng.integers(6_000, 36_000, size=policies), months_per_policy)
    kilowatts = np.repeat(rng.integers(45, 180, size=policies), months_per_policy)
    frequency = np.repeat(np.repeat(scenario["frequency"], 70), months_per_policy)
    risk = np.clip(frequency * (0.6 + kilowatts / 240), 0, 1)
    has_claim = rng.random(records) < risk
    severity = insured * rng.lognormal(mean=-2.7, sigma=0.45, size=records)
    claims = np.where(has_claim, severity * scenario["severity_multiplier"], 0)
    return pd.DataFrame(
        {
            "PolicyID": np.repeat(np.arange(1, policies + 1), months_per_policy),
            "TransactionMonth": np.tile(months.to_numpy(), policies),
            "Province": np.repeat(provinces, months_per_policy),
            "TotalPremium": np.round(38 + insured * 0.0018 + kilowatts * 0.09, 2),
            "TotalClaims": np.round(claims, 2),
            "SumInsured": insured,
            "kilowatts": kilowatts,
        }
    )


@lru_cache(maxsize=len(SCENARIOS))
def demo_report(selected: str) -> dict:
    frame = synthetic_portfolio(SCENARIOS[selected])
    return {
        "portfolio": summarize_portfolio(frame),
        "model": evaluate_claims_model(frame),
        "rates": analyze_claim_rates(frame),
    }


@app.get("/")
def index():
    selected = request.args.get("scenario", "balanced")
    if selected not in SCENARIOS:
        selected = "balanced"
    return render_template(
        "index.html",
        scenario=SCENARIOS[selected],
        selected=selected,
        scenarios=SCENARIOS,
        github_url=GITHUB_URL,
        **demo_report(selected),
    )


@app.get("/health")
def health():
    return {"status": "ok"}
