"""
Covariate Balance Diagnostics
--------------------------------
Computes Standardized Mean Differences (SMD) for each matching covariate
before and after Propensity Score Matching, following the standard
comparative-effectiveness convention:
    |SMD| < 0.10   -> well balanced
    0.10 <= |SMD| < 0.25 -> caution
    |SMD| >= 0.25  -> imbalance remains, consider re-matching / stratifying

This is the diagnostic that should accompany any "N pairs matched" claim --
a match count alone does not establish that confounding was actually
addressed. Run after outcomes_analysis.py has produced psm_matched_cohort.csv.

Run standalone via:
    python covariate_balance.py --baseline ../outputs/features.csv \
        --matched ../outputs/psm_matched_cohort.csv --outdir ../outputs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CONTINUOUS_COVARIATES = ["Age", "ISS_Score", "BMI"]
BINARY_COVARIATES = ["Pre_Existing_Diabetes"]
MECHANISM_LEVELS = ["Blast", "Blunt", "GSW", "MVC"]

BALANCE_THRESHOLDS = {"balanced": 0.10, "caution": 0.25}


def smd_continuous(a: pd.Series, b: pd.Series) -> float:
    """Standardized mean difference for a continuous covariate."""
    pooled_sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / pooled_sd) if pooled_sd > 0 else 0.0


def smd_binary(a: pd.Series, b: pd.Series) -> float:
    """Standardized mean difference for a binary (0/1) covariate."""
    pa, pb = a.mean(), b.mean()
    pooled = np.sqrt((pa * (1 - pa) + pb * (1 - pb)) / 2)
    return float((pa - pb) / pooled) if pooled > 0 else 0.0


def _flag(smd: float) -> str:
    a = abs(smd)
    if a < BALANCE_THRESHOLDS["balanced"]:
        return "balanced"
    if a < BALANCE_THRESHOLDS["caution"]:
        return "caution"
    return "imbalanced"


def compute_balance_table(
    baseline_df: pd.DataFrame, matched_df: pd.DataFrame, treatment_col: str = "Cohort_Type"
) -> pd.DataFrame:
    """
    Build a before/after SMD table for every covariate used in matching.

    Parameters
    ----------
    baseline_df : full (pre-match) baseline dataframe, one row per patient.
    matched_df : matched-cohort dataframe as produced by
        outcomes_analysis.run_propensity_matching (includes Mechanism_of_Injury
        one-hot columns).
    treatment_col : column identifying Amputation vs. Salvage.

    Returns
    -------
    pd.DataFrame with columns: covariate, smd_before, smd_after, flag.
    """
    rows = []

    amp_base = baseline_df[baseline_df[treatment_col] == "Amputation"]
    salv_base = baseline_df[baseline_df[treatment_col] == "Salvage"]
    amp_match = matched_df[matched_df[treatment_col] == "Amputation"]
    salv_match = matched_df[matched_df[treatment_col] == "Salvage"]

    for col in CONTINUOUS_COVARIATES:
        if col not in baseline_df.columns:
            continue
        before = smd_continuous(amp_base[col], salv_base[col])
        after = smd_continuous(amp_match[col], salv_match[col]) if col in matched_df.columns else np.nan
        rows.append({"covariate": col, "smd_before": before, "smd_after": after})

    for col in BINARY_COVARIATES:
        if col not in baseline_df.columns:
            continue
        before = smd_binary(amp_base[col], salv_base[col])
        after = smd_binary(amp_match[col], salv_match[col]) if col in matched_df.columns else np.nan
        rows.append({"covariate": col, "smd_before": before, "smd_after": after})

    if "Mechanism_of_Injury" in baseline_df.columns:
        mech_dummy_cols = [c for c in matched_df.columns if c.startswith("Mechanism_of_Injury_")]
        for level in MECHANISM_LEVELS:
            a_flag_base = (amp_base["Mechanism_of_Injury"] == level).astype(float)
            s_flag_base = (salv_base["Mechanism_of_Injury"] == level).astype(float)
            before = smd_binary(a_flag_base, s_flag_base)

            dummy_col = f"Mechanism_of_Injury_{level}"
            if dummy_col in matched_df.columns:
                after = smd_binary(
                    amp_match[dummy_col].astype(float), salv_match[dummy_col].astype(float)
                )
            elif mech_dummy_cols:
                # reference category dropped by get_dummies -- reconstruct as "none of the others"
                a_flag = (amp_match[mech_dummy_cols].sum(axis=1) == 0).astype(float)
                s_flag = (salv_match[mech_dummy_cols].sum(axis=1) == 0).astype(float)
                after = smd_binary(a_flag, s_flag)
            else:
                after = np.nan
            rows.append({"covariate": f"Mechanism: {level}", "smd_before": before, "smd_after": after})

    table = pd.DataFrame(rows)
    table["flag"] = table["smd_after"].apply(_flag)
    return table


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Compute pre/post-match covariate balance (SMD).")
    parser.add_argument("--baseline", required=True, help="features.csv (pre-match, patient-level)")
    parser.add_argument("--matched", required=True, help="psm_matched_cohort.csv from outcomes_analysis.py")
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    features = pd.read_csv(args.baseline)
    baseline = (
        features.sort_values("Days_Since_Injury").groupby("Patient_ID").first().reset_index()
        if "Days_Since_Injury" in features.columns
        else features.drop_duplicates("Patient_ID")
    )
    matched = pd.read_csv(args.matched)

    table = compute_balance_table(baseline, matched)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    table.to_csv(outdir / "covariate_balance.csv", index=False)
    with open(outdir / "covariate_balance.json", "w") as f:
        json.dump(table.to_dict(orient="records"), f, indent=2)

    n_imbalanced = (table["flag"] == "imbalanced").sum()
    n_caution = (table["flag"] == "caution").sum()
    print(table.to_string(index=False))
    print(
        f"\n[covariate_balance] {n_imbalanced} imbalanced, {n_caution} caution, "
        f"{len(table) - n_imbalanced - n_caution} balanced covariates post-match."
    )
    if n_imbalanced:
        print(
            "[covariate_balance] WARNING: one or more covariates remain imbalanced "
            "(|SMD| >= 0.25) after matching. Consider a tighter caliper, exact-match "
            "stratification on the offending covariate, or reporting this as a limitation."
        )


if __name__ == "__main__":
    _cli()
