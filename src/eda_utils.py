"""Summarize portfolio exposure and accounting outcomes."""

import pandas as pd


def summarize_portfolio(frame: pd.DataFrame) -> dict:
    """Use rows with both amounts present and include signed adjustments."""
    amounts = frame[["Province", "TotalPremium", "TotalClaims"]].dropna(
        subset=["TotalPremium", "TotalClaims"]
    )
    total_premium = float(amounts["TotalPremium"].sum())
    total_claims = float(amounts["TotalClaims"].sum())
    province_totals = amounts.groupby("Province", dropna=False)[
        ["TotalPremium", "TotalClaims"]
    ].sum()
    provinces = []
    for province, premium, claims in province_totals.itertuples():
        provinces.append(
            {
                "province": None if pd.isna(province) else str(province),
                "premium": float(premium),
                "claims": float(claims),
                "loss_ratio_pct": float(100 * (claims / premium)) if premium > 0 else None,
            }
        )
    return {
        "input_rows": len(frame),
        "rows_with_complete_amounts": len(amounts),
        "rows_missing_policy_id": int(frame["PolicyID"].isna().sum()),
        "rows_missing_province": int(frame["Province"].isna().sum()),
        "total_premium": total_premium,
        "total_claims": total_claims,
        "loss_ratio_pct": 100 * (total_claims / total_premium) if total_premium > 0 else None,
        "by_province": provinces,
    }
