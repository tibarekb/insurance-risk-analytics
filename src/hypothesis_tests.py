"""Explore whether observed claim rates differ by province."""

from math import sqrt

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def analyze_claim_rates(frame: pd.DataFrame) -> dict:
    """Compare province claim rates with one observation per usable policy.

    Rows need a nonblank policy ID and province and a finite claim amount.
    Policies assigned to multiple provinces in the usable rows are excluded.
    A policy has an observed claim if any of its usable rows has TotalClaims > 0.
    """
    required = {"PolicyID", "Province", "TotalClaims"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing columns for province claim-rate analysis: {', '.join(missing)}")

    policy = frame["PolicyID"].astype("string").str.strip()
    province = frame["Province"].astype("string").str.strip()
    claims = pd.to_numeric(frame["TotalClaims"], errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    valid = policy.fillna("").ne("") & province.fillna("").ne("") & np.isfinite(claims)
    usable = pd.DataFrame(
        {"policy": policy, "province": province, "has_claim": claims > 0}
    ).loc[valid]
    policies = usable.groupby("policy", sort=False).agg(
        province=("province", "first"),
        province_count=("province", "nunique"),
        has_claim=("has_claim", "any"),
    )
    single_province = policies["province_count"].eq(1)
    counts = (
        policies.loc[single_province]
        .groupby("province", sort=True)["has_claim"]
        .agg(policy_count="size", claiming_policies="sum")
    )
    counts["policies_without_claim"] = counts["policy_count"] - counts["claiming_policies"]
    province_rates = [
        {
            "province": row.Index,
            "policy_count": int(row.policy_count),
            "claiming_policies": int(row.claiming_policies),
            "claim_rate": float(row.claiming_policies / row.policy_count),
        }
        for row in counts.itertuples()
    ]

    test = {"method": "Pearson chi-square test of independence", "status": "unavailable"}
    if len(counts) < 2:
        test["reason"] = "At least two provinces with usable policies are required."
    elif not counts[["claiming_policies", "policies_without_claim"]].sum().all():
        test["reason"] = "Both claim and no-claim outcomes must be observed."
    else:
        table = counts[["claiming_policies", "policies_without_claim"]].to_numpy()
        result = chi2_contingency(table, correction=False)
        minimum_expected = float(result.expected_freq.min())
        test["min_expected_count"] = minimum_expected
        if minimum_expected < 5:
            test["reason"] = "An expected cell count is below five."
        else:
            test.update(
                status="available",
                statistic=float(result.statistic),
                degrees_of_freedom=int(result.dof),
                p_value=float(result.pvalue),
                cramers_v=sqrt(result.statistic / table.sum()),
            )

    return {
        "policies_analyzed": int(single_province.sum()),
        "rows_excluded_missing_or_invalid": int((~valid).sum()),
        "policies_excluded_multiple_provinces": int((~single_province).sum()),
        "province_rates": province_rates,
        "test": test,
        "interpretation": (
            "These unadjusted rates reflect observed claims over the supplied data, with no "
            "adjustment for exposure time or policy mix. The test is exploratory."
        ),
    }
