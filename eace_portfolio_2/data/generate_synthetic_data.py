"""
generate_synthetic_data.py
---------------------------------
Generates synthetic military/VA extremity-trauma datasets that conform to the
Data Dictionary in Section 6 of the TSD (EACE-2026-0011).

NOTE ON DATA SOURCING:
The TSD's final line requests checking MIMIC-III/IV for data simulation.
MIMIC-III/IV are real, credentialed, de-identified ICU datasets (PhysioNet) that:
  (a) require completing CITI human-subjects training + a signed data use agreement,
  (b) do NOT contain military-specific fields (MOS, blast exposure, K-Level,
      Return-to-Duty status, SMFA scores) needed by this project, and
  (c) cannot be bundled or auto-downloaded by a script without your own
      credentialed PhysioNet account.
This generator instead produces fully synthetic data shaped exactly like the
Section 6 schema, with clinically plausible distributions and correlations,
so the entire pipeline (Modules 1-7) runs end-to-end with zero real patient
data. When you're ready to move to real data, point Module 1's loader at your
DoW/VA/FITBIR/NTRR/METALS extracts (and, if you want ICU comparator data,
pull MIMIC-IV yourself via your credentialed PhysioNet access) -- no code
changes should be needed beyond column-name mapping.
"""

import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(7)

N_PATIENTS = 550
BRANCHES = ["Army", "Marines", "Navy", "Air Force", "Coast Guard"]
MOS_POOL = [f"MOS-{i:02d}" for i in range(1, 24)]
MECHANISMS = ["Blast", "GSW", "Blunt", "MVC"]
AMP_LEVELS = ["AKA", "BKA", "TFA", "TTA", "Partial Foot"]

OUTPUT_DIR = Path(__file__).parent


def generate_patients(n=N_PATIENTS):
    patient_id = [f"MIL-{20000+i}" for i in range(n)]
    age = rng.integers(19, 55, size=n)
    branch = rng.choice(BRANCHES, size=n, p=[0.40, 0.24, 0.18, 0.14, 0.04])
    mos = rng.choice(MOS_POOL, size=n)
    iss = np.clip(rng.normal(19, 8.5, size=n), 4, 75).round().astype(int)
    bmi = np.clip(rng.normal(26.5, 3.7, size=n), 17, 42).round(1)
    mechanism = rng.choice(MECHANISMS, size=n, p=[0.35, 0.28, 0.22, 0.15])
    diabetes = rng.choice([0, 1], size=n, p=[0.93, 0.07])

    # cohort assignment: higher ISS / blast -> more likely amputation
    amp_logit = -1.35 + 0.048 * (iss - 20) + 0.55 * (mechanism == "Blast").astype(float)
    amp_prob = 1 / (1 + np.exp(-amp_logit))
    cohort = np.where(rng.random(n) < amp_prob, "Amputation", "Salvage")
    amp_level = np.where(
        cohort == "Amputation",
        rng.choice(AMP_LEVELS, size=n),
        "N/A",
    )

    # ICD-10-PCS style code: amputation procedures start with '84'
    icd_pcs = np.where(
        cohort == "Amputation",
        [f"84.{rng.integers(0,9)}{rng.integers(0,9)}" for _ in range(n)],
        [f"79.{rng.integers(0,9)}{rng.integers(0,9)}" for _ in range(n)],
    )

    surgeries_30d = np.clip(rng.poisson(2.0, size=n) + (cohort == "Amputation"), 1, 12)

    injury_date = pd.to_datetime("2018-06-01") + pd.to_timedelta(
        rng.integers(0, 2200, size=n), unit="D"
    )

    return pd.DataFrame(
        {
            "Patient_ID": patient_id,
            "Branch": branch,
            "MOS": mos,
            "Age": age,
            "ISS_Score": iss,
            "BMI": bmi,
            "Mechanism_of_Injury": mechanism,
            "Pre_Existing_Diabetes": diabetes,
            "Cohort_Type": cohort,
            "Amputation_Level": amp_level,
            "ICD_10_PCS": icd_pcs,
            "Surgeries_First_30d": surgeries_30d,
            "Injury_Date": injury_date,
        }
    )


def generate_followups(patients_df, timepoints=(30, 90, 180, 365, 730)):
    """Longitudinal SMFA / PTSD / RTD / rehab records, one row per patient-timepoint."""
    rows = []
    for _, p in patients_df.iterrows():
        is_amp = p["Cohort_Type"] == "Amputation"
        # baseline severity influences trajectory
        base_mobility_deficit = 52 if is_amp else 37
        base_mobility_deficit += 0.42 * (p["ISS_Score"] - 19)

        for t in timepoints:
            # functional recovery over time (both cohorts improve, salvage plateaus differently)
            recovery = min(t / 730, 1.0)
            mobility_deficit = base_mobility_deficit * (1 - 0.52 * recovery)
            smfa_mobility = np.clip(
                100 - mobility_deficit + rng.normal(0, 8.5), 0, 100
            ).round(1)

            emotional_base = 33 if is_amp else 24
            smfa_emotional = np.clip(
                emotional_base * (1 - 0.38 * recovery) + rng.normal(0, 10), 0, 100
            ).round(1)

            pcl5 = np.clip(
                rng.normal(18 + (11 if is_amp else 5) * (1 - recovery * 0.55), 12), 0, 80
            ).round().astype(int)

            time_to_rehab = max(1, int(rng.normal(8 if is_amp else 4.5, 3)))

            # daily step count proxy (wearable) -- lower for higher deficit
            daily_steps = int(np.clip(9200 - mobility_deficit * 68 + rng.normal(0, 850), 300, 14000))
            gait_symmetry = np.clip(rng.normal(0.91 if not is_amp else 0.74, 0.08), 0.3, 1.0).round(2)

            rows.append(
                {
                    "Patient_ID": p["Patient_ID"],
                    "Days_Post_Injury": t,
                    "SMFA_Mobility": smfa_mobility,
                    "SMFA_Emotional": smfa_emotional,
                    "PTSD_Checklist": pcl5,
                    "Time_to_Rehab": time_to_rehab,
                    "Daily_Step_Count": daily_steps,
                    "Gait_Symmetry_Index": gait_symmetry,
                }
            )
    return pd.DataFrame(rows)


def generate_rtd_outcomes(patients_df, followups_df):
    """Return-to-Duty status at 24 months, function of ISS, cohort, mobility, PTSD, rank/MOS."""
    f24 = followups_df[followups_df["Days_Post_Injury"] == 730].set_index("Patient_ID")
    rows = []
    for _, p in patients_df.iterrows():
        pid = p["Patient_ID"]
        if pid not in f24.index:
            continue
        mob = f24.loc[pid, "SMFA_Mobility"]
        pcl = f24.loc[pid, "PTSD_Checklist"]
        logit = (
            -0.85
            + 0.041 * (mob - 50)
            - 0.033 * (pcl - 20)
            - 0.82 * (p["Cohort_Type"] == "Amputation")
            - 0.021 * (p["ISS_Score"] - 19)
            + rng.normal(0, 0.6)
        )
        prob = 1 / (1 + np.exp(-logit))
        rtd = bool(rng.random() < prob)
        rows.append({"Patient_ID": pid, "Return_to_Duty": rtd})
    return pd.DataFrame(rows)


def main():
    patients = generate_patients()
    followups = generate_followups(patients)
    rtd = generate_rtd_outcomes(patients, followups)

    patients.to_csv(OUTPUT_DIR / "military_source.csv", index=False)
    followups.to_csv(OUTPUT_DIR / "va_source.csv", index=False)
    rtd.to_csv(OUTPUT_DIR / "civilian_source.csv", index=False)

    print(f"Wrote {len(patients)} patients -> military_source.csv")
    print(f"Wrote {len(followups)} follow-up records -> va_source.csv")
    print(f"Wrote {len(rtd)} RTD outcome records -> civilian_source.csv")


if __name__ == "__main__":
    main()
