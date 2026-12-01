"""End-to-end demonstration of the leakage-controlled dysglycemia ML pipeline on synthetic data."""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier

from src.calibration_eval import (
    apply_ovr_sigmoid,
    crossfit_ovr_sigmoid,
    decision_curve_analysis,
    evaluate_dysglycemia_screening,
    evaluate_multiclass,
    fit_ovr_sigmoid,
    select_dysglycemia_threshold,
    should_retain_calibration,
)
from src.preprocessing import (
    grouped_rf_permutation_importance,
    make_preprocessor,
    map_transformed_to_original,
)
from src.synthetic_data import (
    BINARIES,
    CATEGORICALS,
    CONTINUOUS,
    ORDINAL,
    PREDICTORS,
    TARGET_COL,
    generate_synthetic_cohort,
)


def build_candidate_models(seed: int) -> dict[str, object]:
    models: dict[str, object] = {
        "logistic_regression_balanced": LogisticRegression(
            C=0.1, max_iter=2000, class_weight="balanced", random_state=seed
        ),
        "random_forest_balanced": RandomForestClassifier(
            n_estimators=300, max_depth=14, min_samples_leaf=4, class_weight="balanced", random_state=seed, n_jobs=-1
        ),
        "mlp_unweighted": MLPClassifier(
            hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=300, early_stopping=True, random_state=seed
        ),
    }
    try:
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
        )
    except ImportError:
        pass
    return models


def main() -> None:
    parser = argparse.ArgumentParser(description="Run synthetic STEPS-like dysglycemia ML pipeline.")
    parser.add_argument("--n-samples", type=int, default=3000, help="Synthetic cohort size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    df = generate_synthetic_cohort(n_samples=args.n_samples, seed=args.seed)
    X = df[PREDICTORS]
    y = df[TARGET_COL].to_numpy(dtype=int)

    # 1. Seal held-out test set (20%, outcome-stratified)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=args.seed
    )
    print(f"Cohort: n={len(df)} | Development: n={len(X_dev)} | Sealed Test: n={len(X_test)}")

    # 2. Outer 5-fold CV for unbiased OOF model selection (preprocessing fitted per fold)
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    models = build_candidate_models(args.seed)
    oof_probs: dict[str, np.ndarray] = {name: np.zeros((len(X_dev), 3)) for name in models}
    fold_ids = np.zeros(len(X_dev), dtype=int)

    for fold_idx, (tr, va) in enumerate(outer_cv.split(X_dev, y_dev)):
        fold_ids[va] = fold_idx
        prep = make_preprocessor(CONTINUOUS, ORDINAL, CATEGORICALS, BINARIES)
        X_tr = prep.fit_transform(X_dev.iloc[tr])
        X_va = prep.transform(X_dev.iloc[va])
        for name, template in models.items():
            clf = build_candidate_models(args.seed + fold_idx)[name]
            clf.fit(X_tr, y_dev[tr])
            oof_probs[name][va] = clf.predict_proba(X_va)

    print("\n--- Out-of-Fold Model Comparison (Development Set) ---")
    oof_summary = []
    for name, probs in oof_probs.items():
        m = evaluate_multiclass(y_dev, probs)
        oof_summary.append({"model": name, **{k: round(v, 4) for k, v in m.items()}})
    oof_df = pd.DataFrame(oof_summary).sort_values("macro_f1", ascending=False)
    print(oof_df[["model", "macro_f1", "macro_ovr_auroc", "diabetes_ovr_auroc", "multiclass_brier"]].to_string(index=False))

    best_name = str(oof_df.iloc[0]["model"])
    print(f"\nSelected model family by OOF macro-F1: {best_name}")

    # 3. Cross-fitted probability calibration decision & locked screening threshold (development only)
    raw_oof = oof_probs[best_name]
    cal_oof = crossfit_ovr_sigmoid(raw_oof, y_dev, fold_ids, seed=args.seed)
    raw_q = evaluate_multiclass(y_dev, raw_oof)
    cal_q = evaluate_multiclass(y_dev, cal_oof)
    use_cal = should_retain_calibration(raw_q, cal_q)
    dev_probs = cal_oof if use_cal else raw_oof
    print(
        f"Calibration gate -> retained={use_cal} "
        f"(Brier: {raw_q['multiclass_brier']:.4f} -> {cal_q['multiclass_brier']:.4f}, "
        f"LogLoss: {raw_q['multiclass_log_loss']:.4f} -> {cal_q['multiclass_log_loss']:.4f})"
    )

    y_dev_dys = (y_dev >= 1).astype(int)
    p_dev_dys = dev_probs[:, 1] + dev_probs[:, 2]
    locked_threshold = select_dysglycemia_threshold(y_dev_dys, p_dev_dys, target_sensitivity=0.90)
    print(f"Locked development dysglycemia threshold (>=90% sensitivity): {locked_threshold:.4f}")

    # 4. Fit frozen final pipeline on full development set
    final_prep = make_preprocessor(CONTINUOUS, ORDINAL, CATEGORICALS, BINARIES)
    X_dev_t = final_prep.fit_transform(X_dev)
    _, _, group_indices = map_transformed_to_original(final_prep, CONTINUOUS, ORDINAL, CATEGORICALS, BINARIES)
    perm_df = grouped_rf_permutation_importance(X_dev_t, y_dev, group_indices, seed=args.seed, n_splits=3, n_repeats=3)

    final_model = build_candidate_models(args.seed)[best_name]
    final_model.fit(X_dev_t, y_dev)
    final_calibrators = fit_ovr_sigmoid(raw_oof, y_dev, seed=args.seed) if use_cal else None

    # 5. Single evaluation on sealed held-out test set
    X_test_t = final_prep.transform(X_test)
    test_probs_raw = final_model.predict_proba(X_test_t)
    test_probs = apply_ovr_sigmoid(final_calibrators, test_probs_raw) if final_calibrators else test_probs_raw

    test_mc = evaluate_multiclass(y_test, test_probs)
    test_dys = evaluate_dysglycemia_screening(
        (y_test >= 1).astype(int), test_probs[:, 1] + test_probs[:, 2], locked_threshold
    )
    dca = decision_curve_analysis((y_test >= 1).astype(int), test_probs[:, 1] + test_probs[:, 2])

    print("\n--- Held-Out Test Set Multiclass Performance ---")
    for k, v in test_mc.items():
        print(f"  {k:24s}: {v:.4f}")

    print("\n--- Held-Out Dysglycemia Screening (Locked Threshold) ---")
    for k, v in test_dys.items():
        print(f"  {k:24s}: {v:.4f}")

    print("\n--- Top 8 Variables by Grouped Permutation Importance (Development) ---")
    print(perm_df.head(8).to_string(index=False))

    print("\n--- Decision Curve Analysis (Sample Thresholds) ---")
    print(dca.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
