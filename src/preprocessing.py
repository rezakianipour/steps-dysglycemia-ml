"""Leakage-safe preprocessing and grouped variable-level feature selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler


def make_preprocessor(
    continuous: list[str],
    ordinal: list[str],
    categoricals: list[str],
    binaries: list[str],
) -> ColumnTransformer:
    """Create a Yeo-Johnson + scaling + one-hot ColumnTransformer returning a DataFrame."""
    preprocessor = ColumnTransformer(
        [
            ("continuous", PowerTransformer(method="yeo-johnson", standardize=True), continuous),
            ("ordinal", StandardScaler(), ordinal),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categoricals),
            ("binary", "passthrough", binaries),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def map_transformed_to_original(
    preprocessor: ColumnTransformer,
    continuous: list[str],
    ordinal: list[str],
    categoricals: list[str],
    binaries: list[str],
) -> tuple[list[str], np.ndarray, dict[str, np.ndarray]]:
    """Map one-hot encoded columns back to their original clinical variable groups."""
    transformed = preprocessor.get_feature_names_out().tolist()
    onehot = preprocessor.named_transformers_["categorical"]
    originals = (
        list(continuous)
        + list(ordinal)
        + sum(([v] * len(levels) for v, levels in zip(categoricals, onehot.categories_)), [])
        + list(binaries)
    )
    if len(originals) != len(transformed):
        raise AssertionError("Transformed feature names do not match original variable mapping.")
    originals_arr = np.asarray(originals, dtype=object)
    group_indices = {v: np.where(originals_arr == v)[0] for v in pd.unique(originals_arr)}
    return transformed, originals_arr, group_indices


def grouped_rf_permutation_importance(
    X: pd.DataFrame,
    y: np.ndarray,
    group_indices: dict[str, np.ndarray],
    seed: int = 42,
    n_splits: int = 3,
    n_repeats: int = 5,
) -> pd.DataFrame:
    """Estimate variable-level macro-F1 drop by jointly permuting all OHE columns per variable."""
    drops: dict[str, list[float]] = {v: [] for v in group_indices}
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_arr = np.asarray(y, dtype=int)

    for split_idx, (tr, va) in enumerate(cv.split(X, y_arr)):
        rf = RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=seed + split_idx, n_jobs=-1
        )
        rf.fit(X.iloc[tr], y_arr[tr])
        baseline = f1_score(y_arr[va], rf.predict(X.iloc[va]), average="macro")
        rng = np.random.default_rng(seed + split_idx)

        X_va = X.iloc[va]
        for variable, cols in group_indices.items():
            for _ in range(n_repeats):
                X_perm = X_va.copy()
                perm = rng.permutation(len(va))
                X_perm.iloc[:, cols] = X_va.iloc[perm, cols].to_numpy()
                score = f1_score(y_arr[va], rf.predict(X_perm), average="macro")
                drops[variable].append(baseline - score)

    return (
        pd.DataFrame(
            {
                "variable": list(drops.keys()),
                "mean_macro_f1_drop": [float(np.mean(v)) for v in drops.values()],
                "sd_macro_f1_drop": [float(np.std(v, ddof=1)) for v in drops.values()],
            }
        )
        .sort_values("mean_macro_f1_drop", ascending=False)
        .reset_index(drop=True)
    )
