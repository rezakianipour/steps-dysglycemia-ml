# Non-Laboratory Machine Learning for Diabetes, Prediabetes & Dysglycemia Screening

A leakage-controlled, calibrated multiclass machine-learning pipeline developed for my M.D. thesis at **Tehran University of Medical Sciences (TUMS)** using the 2021 Iran Non-Communicable Diseases Risk Factors Survey (STEPS 2021; *n* = 16,826 adults aged ≥25 years).

> **Data Privacy Notice:** The original national STEPS 2021 survey dataset is restricted and cannot be redistributed publicly. This repository provides the clean, modular scientific methodology (with server-specific checkpointing removed) together with a **synthetic cohort generator** matching the 24-predictor schema so the full pipeline can be executed and verified out of the box.

---

## Methodological Highlights

1. **Sealed Held-Out Evaluation:** Outcome-stratified split allocating 80% to development (*n* = 13,460) and 20% to a sealed held-out test set (*n* = 3,366) touched strictly once after all modeling decisions are frozen.
2. **Leakage-Safe Preprocessing:** `ColumnTransformer` applying Yeo–Johnson `PowerTransformer` to continuous features, `StandardScaler` to ordinal predictors, `OneHotEncoder` to nominal categoricals, and passthrough for binary indicators—fitted strictly inside training folds.
3. **Dual Grouped Feature Selection:** Maps one-hot encoded indicators back to original clinical variables and intersects **Logistic Group Lasso** with **grouped Random Forest permutation importance** inside each outer fold.
4. **Model Comparison & Nested Tuning:** Compares five model families—Logistic Regression, Random Forest, XGBoost, CatBoost, and Multilayer Perceptron (ANN)—under balanced vs. unweighted training with 5-fold outer CV and 3-fold inner hyperparameter tuning (Optuna TPE / `RandomizedSearchCV`), selecting by pooled out-of-fold (OOF) `macro-F1`.
5. **Cross-Fitted Probability Calibration & Locked Screening Threshold:** Evaluates class-wise one-vs-rest sigmoid calibration via development cross-fitting (retaining calibration only under prespecified Brier/log-loss gain and AUROC-preservation gates), then fixes a composite **dysglycemia** (`P(prediabetes) + P(diabetes)`) screening threshold maximizing specificity subject to ≥90% development sensitivity.
6. **Clinical Utility & Interpretability:** Evaluates held-out clinical net benefit with **Decision Curve Analysis (DCA)**, estimates uncertainty via 1,000-iteration bootstrap 95% CIs (and Holm-adjusted paired bootstrap comparisons), and computes **grouped permutation importance** and aggregated one-hot **SHAP** values.

---

## Summary of Held-Out Thesis Results (STEPS 2021, *n* = 3,366)

Selected final model: **Class-weighted Random Forest (21 non-laboratory predictors)** with cross-fitted class-wise sigmoid calibration.

| Metric (Held-Out Test Set) | Estimate | 95% Bootstrap CI |
| :--- | :---: | :---: |
| Macro-F1 (3-class) | **0.550** | 0.532 – 0.568 |
| Macro One-vs-Rest AUROC | **0.738** | — |
| Diabetes One-vs-Rest AUROC | **0.835** | — |
| Prediabetes One-vs-Rest AUROC | **0.627** | — |
| Dysglycemia Screening Sensitivity (locked threshold) | **90.17%** | 88.96% – 91.41% |
| Dysglycemia Screening Specificity (locked threshold) | **38.62%** | — |

---

## Repository Structure

```text
steps-dysglycemia-ml/
├── README.md
├── requirements.txt
├── LICENSE
├── run_demo.py                 # End-to-end reproducible run on synthetic cohort
└── src/
    ├── __init__.py
    ├── synthetic_data.py       # Privacy-safe synthetic 24-predictor generator
    ├── preprocessing.py        # Yeo-Johnson ColumnTransformer & grouped RF importance
    └── calibration_eval.py     # Multiclass metrics, cross-fitted sigmoid calibration, DCA
```

---

## Quickstart (Synthetic Cohort Demo)

```bash
pip install -r requirements.txt
python run_demo.py --n-samples 3000
```

This runs the complete leakage-controlled split, Yeo–Johnson preprocessing, grouped feature selection, 5-fold outer CV model comparison, cross-fitted sigmoid calibration gate, locked ≥90%-sensitivity dysglycemia threshold selection, Decision Curve Analysis, and held-out test evaluation on a synthetic cohort.

---

## Citation

## Reference

This repository accompanies my M.D. thesis at Tehran University of Medical Sciences (a peer-reviewed manuscript based on this work is currently in preparation):

> Kianipour R. *Designing a diagnostic model for diabetes and prediabetes using machine learning and data from the 2021 Non-Communicable Diseases Risk Factors Survey (STEPS).* M.D. Thesis, School of Medicine, Tehran University of Medical Sciences (Expected defense: January 2027). Supervised by Dr. Mojtaba Sedaghat and Dr. Samaneh Akbarpour.
