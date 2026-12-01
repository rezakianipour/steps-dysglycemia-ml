"""Multiclass metrics, cross-fitted one-vs-rest sigmoid calibration, threshold locking, and DCA."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)

CLASS_ORDER = np.array([0, 1, 2])


def multiclass_brier(y: np.ndarray, p: np.ndarray) -> float:
    onehot = np.eye(3)[np.asarray(y, dtype=int)]
    return float(np.mean(np.sum((onehot - np.asarray(p, dtype=float)) ** 2, axis=1)))


def calibration_intercept_slope(y_binary: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Compute logistic calibration intercept and slope on clipped logit probabilities."""
    p_clip = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    y_bin = np.asarray(y_binary, dtype=int)
    if len(np.unique(y_bin)) < 2:
        return np.nan, np.nan
    lr = LogisticRegression(C=1e6, solver="lbfgs").fit(logit(p_clip).reshape(-1, 1), y_bin)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def evaluate_multiclass(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Compute core 3-class discrimination, classification, and probability quality metrics."""
    y_arr = np.asarray(y, dtype=int)
    p_arr = np.asarray(p, dtype=float)
    pred = CLASS_ORDER[p_arr.argmax(axis=1)]
    return {
        "accuracy": float(accuracy_score(y_arr, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_arr, pred)),
        "macro_f1": float(f1_score(y_arr, pred, average="macro")),
        "macro_ovr_auroc": float(roc_auc_score(y_arr, p_arr, multi_class="ovr", average="macro")),
        "diabetes_ovr_auroc": float(roc_auc_score((y_arr == 2).astype(int), p_arr[:, 2])),
        "prediabetes_ovr_auroc": float(roc_auc_score((y_arr == 1).astype(int), p_arr[:, 1])),
        "macro_ovr_auprc": float(average_precision_score(np.eye(3)[y_arr], p_arr, average="macro")),
        "multiclass_log_loss": float(log_loss(y_arr, p_arr, labels=CLASS_ORDER)),
        "multiclass_brier": multiclass_brier(y_arr, p_arr),
    }


def fit_ovr_sigmoid(p: np.ndarray, y: np.ndarray, seed: int = 42) -> list[LogisticRegression]:
    """Fit class-wise one-vs-rest Platt/sigmoid calibrators on logit probabilities."""
    p_arr = np.asarray(p, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    return [
        LogisticRegression(C=1e6, solver="lbfgs", random_state=seed + i).fit(
            logit(np.clip(p_arr[:, i], 1e-6, 1.0 - 1e-6)).reshape(-1, 1),
            (y_arr == i).astype(int),
        )
        for i in range(3)
    ]


def apply_ovr_sigmoid(calibrators: list[LogisticRegression], p: np.ndarray) -> np.ndarray:
    """Apply fitted class-wise sigmoid calibrators and renormalize probabilities to sum to 1."""
    p_arr = np.asarray(p, dtype=float)
    q = np.column_stack(
        [
            cal.predict_proba(logit(np.clip(p_arr[:, i], 1e-6, 1.0 - 1e-6)).reshape(-1, 1))[:, 1]
            for i, cal in enumerate(calibrators)
        ]
    )
    return q / q.sum(axis=1, keepdims=True)


def crossfit_ovr_sigmoid(p: np.ndarray, y: np.ndarray, folds: np.ndarray, seed: int = 42) -> np.ndarray:
    """Evaluate one-vs-rest sigmoid calibration strictly out-of-fold via cross-fitting."""
    q = np.zeros_like(p, dtype=float)
    for fold in sorted(np.unique(folds)):
        va = np.where(folds == fold)[0]
        tr = np.where(folds != fold)[0]
        q[va] = apply_ovr_sigmoid(fit_ovr_sigmoid(p[tr], y[tr], seed=seed), p[va])
    return q


def should_retain_calibration(
    raw_metrics: dict[str, float],
    cal_metrics: dict[str, float],
    min_relative_gain: float = 0.01,
    max_auc_loss: float = 0.01,
) -> bool:
    """Prespecified decision gate for accepting cross-fitted probability calibration."""
    b_gain = (raw_metrics["multiclass_brier"] - cal_metrics["multiclass_brier"]) / raw_metrics["multiclass_brier"]
    l_gain = (raw_metrics["multiclass_log_loss"] - cal_metrics["multiclass_log_loss"]) / raw_metrics["multiclass_log_loss"]
    no_worsening = (
        cal_metrics["multiclass_brier"] <= raw_metrics["multiclass_brier"] * 1.005
        and cal_metrics["multiclass_log_loss"] <= raw_metrics["multiclass_log_loss"] * 1.005
    )
    auc_ok = cal_metrics["macro_ovr_auroc"] >= raw_metrics["macro_ovr_auroc"] - max_auc_loss
    return bool(max(b_gain, l_gain) >= min_relative_gain and no_worsening and auc_ok)


def select_dysglycemia_threshold(
    y_dys: np.ndarray, p_dys: np.ndarray, target_sensitivity: float = 0.90
) -> float:
    """Select the highest threshold maximizing specificity subject to >= target sensitivity."""
    y_bin = np.asarray(y_dys, dtype=int)
    p_arr = np.asarray(p_dys, dtype=float)
    candidates = np.unique(np.round(p_arr, 5))

    best_thresh = 0.0
    best_spec = -1.0
    for thr in candidates:
        pred = (p_arr >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_bin, pred, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        if sens >= target_sensitivity and (spec > best_spec or (spec == best_spec and thr > best_thresh)):
            best_spec = spec
            best_thresh = float(thr)
    return best_thresh


def evaluate_dysglycemia_screening(y_dys: np.ndarray, p_dys: np.ndarray, threshold: float) -> dict[str, float]:
    """Evaluate binary dysglycemia screening at a pre-locked probability threshold."""
    y_bin = np.asarray(y_dys, dtype=int)
    p_arr = np.asarray(p_dys, dtype=float)
    pred = (p_arr >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_bin, pred, labels=[0, 1]).ravel()
    intercept, slope = calibration_intercept_slope(y_bin, p_arr)
    return {
        "threshold": float(threshold),
        "auroc": float(roc_auc_score(y_bin, p_arr)),
        "auprc": float(average_precision_score(y_bin, p_arr)),
        "brier_score": float(brier_score_loss(y_bin, p_arr)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "screen_positive_rate": float(pred.mean()),
    }


def decision_curve_analysis(
    y_dys: np.ndarray, p_dys: np.ndarray, thresholds: np.ndarray | None = None
) -> pd.DataFrame:
    """Compute net benefit of model-guided referral vs. refer-all and refer-none strategies."""
    y_bin = np.asarray(y_dys, dtype=int)
    p_arr = np.asarray(p_dys, dtype=float)
    n = len(y_bin)
    prevalence = float(y_bin.mean())
    if thresholds is None:
        thresholds = np.arange(0.05, 0.81, 0.05)

    rows = []
    for pt in thresholds:
        pred = (p_arr >= pt).astype(int)
        tp = int(((pred == 1) & (y_bin == 1)).sum())
        fp = int(((pred == 1) & (y_bin == 0)).sum())
        weight = pt / (1.0 - pt)
        nb_model = (tp / n) - (fp / n) * weight
        nb_all = prevalence - (1.0 - prevalence) * weight
        rows.append(
            {
                "threshold": round(float(pt), 3),
                "net_benefit_model": round(float(nb_model), 4),
                "net_benefit_refer_all": round(float(nb_all), 4),
                "net_benefit_refer_none": 0.0,
            }
        )
    return pd.DataFrame(rows)
