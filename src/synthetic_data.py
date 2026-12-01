"""Privacy-safe synthetic cohort generator mirroring the 24-predictor STEPS schema."""

from __future__ import annotations

import numpy as np
import pandas as pd

BINARIES = [
    "sex",
    "urban_residence",
    "family_history_diabetes",
    "cardiovascular_history",
    "antihypertensive_med",
    "lipid_lowering_med",
    "family_history_premature_cvd",
    "alcohol_use",
]

CATEGORICALS = [
    "marital_status",
    "occupation",
    "smoking_status",
    "insurance_type",
]

ORDINAL = [
    "health_utility_index",
    "diet_quality_score",
    "physical_activity_level",
]

CONTINUOUS = [
    "age",
    "daily_fruit_servings",
    "daily_veg_servings",
    "physical_activity_min",
    "mean_systolic_bp",
    "mean_diastolic_bp",
    "bmi",
    "waist_hip_ratio",
    "sitting_time_min",
]

PREDICTORS = BINARIES + CATEGORICALS + ORDINAL + CONTINUOUS
TARGET_COL = "glycemic_status"  # 0: normal, 1: prediabetes, 2: diabetes


def generate_synthetic_cohort(n_samples: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic 24-predictor cohort with 3-class glycemic status.

    No real participant records from STEPS 2021 are used or encoded.
    """
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(48.0, 14.5, n_samples), 25, 88)
    sex = rng.binomial(1, 0.52, n_samples)
    urban = rng.binomial(1, 0.72, n_samples)
    fam_dm = rng.binomial(1, 0.24, n_samples)
    cvd = rng.binomial(1, 1 / (1 + np.exp(-(0.06 * (age - 65)))), n_samples)
    htn_med = rng.binomial(1, 1 / (1 + np.exp(-(0.07 * (age - 58)))), n_samples)
    lipid_med = rng.binomial(1, 1 / (1 + np.exp(-(0.06 * (age - 60) + 0.5 * cvd))), n_samples)
    fam_cvd = rng.binomial(1, 0.18, n_samples)
    alcohol = rng.binomial(1, 0.08, n_samples)

    bmi = np.clip(rng.normal(27.2 + 0.03 * (age - 45), 4.8, n_samples), 16.5, 48.0)
    whr = np.clip(rng.normal(0.89 + 0.008 * (bmi - 27) + 0.04 * (1 - sex), 0.07, n_samples), 0.65, 1.25)
    sbp = np.clip(rng.normal(122 + 0.45 * (age - 45) + 0.6 * (bmi - 27), 16.0, n_samples), 85, 210)
    dbp = np.clip(rng.normal(77 + 0.18 * (age - 45) + 0.35 * (bmi - 27), 10.0, n_samples), 50, 130)
    fruit = np.clip(rng.exponential(1.6, n_samples), 0, 10)
    veg = np.clip(rng.exponential(1.9, n_samples), 0, 10)
    pa_min = np.clip(rng.gamma(2.0, 45.0, n_samples), 0, 600)
    sit_min = np.clip(rng.normal(240 + 40 * urban, 110, n_samples), 30, 840)

    marital = rng.choice(["married", "single", "widowed", "divorced"], size=n_samples, p=[0.74, 0.14, 0.08, 0.04])
    occupation = rng.choice(["employed", "homemaker", "retired", "unemployed"], size=n_samples, p=[0.44, 0.34, 0.14, 0.08])
    smoking = rng.choice(["never", "former", "current"], size=n_samples, p=[0.76, 0.08, 0.16])
    insurance = rng.choice(["public_a", "public_b", "private", "uninsured"], size=n_samples, p=[0.48, 0.32, 0.12, 0.08])

    health_idx = rng.integers(1, 6, size=n_samples)
    diet_score = rng.integers(1, 6, size=n_samples)
    pa_level = rng.integers(0, 3, size=n_samples)

    # Latent metabolic risk driving 3-class glycemic outcome
    z_risk = (
        0.055 * (age - 50)
        + 0.085 * (bmi - 27)
        + 4.5 * (whr - 0.90)
        + 0.75 * fam_dm
        + 0.55 * htn_med
        + 0.45 * lipid_med
        + 0.012 * (sbp - 125)
        - 0.0015 * (pa_min - 90)
        + rng.normal(0.0, 1.05, n_samples)
    )
    # Thresholds tuned for realistic population prevalence (~58% normal, ~27% prediabetes, ~15% diabetes)
    y = np.zeros(n_samples, dtype=int)
    y[(z_risk >= 0.25) & (z_risk < 1.35)] = 1
    y[z_risk >= 1.35] = 2

    df = pd.DataFrame(
        {
            "sex": sex,
            "urban_residence": urban,
            "family_history_diabetes": fam_dm,
            "cardiovascular_history": cvd,
            "antihypertensive_med": htn_med,
            "lipid_lowering_med": lipid_med,
            "family_history_premature_cvd": fam_cvd,
            "alcohol_use": alcohol,
            "marital_status": marital,
            "occupation": occupation,
            "smoking_status": smoking,
            "insurance_type": insurance,
            "health_utility_index": health_idx,
            "diet_quality_score": diet_score,
            "physical_activity_level": pa_level,
            "age": np.round(age, 1),
            "daily_fruit_servings": np.round(fruit, 2),
            "daily_veg_servings": np.round(veg, 2),
            "physical_activity_min": np.round(pa_min, 1),
            "mean_systolic_bp": np.round(sbp, 1),
            "mean_diastolic_bp": np.round(dbp, 1),
            "bmi": np.round(bmi, 2),
            "waist_hip_ratio": np.round(whr, 3),
            "sitting_time_min": np.round(sit_min, 1),
            TARGET_COL: y,
        }
    )
    return df
