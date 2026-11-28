"""
Reproducible training and evaluation script for the AquaPredict Water Potability model.

Pipeline:
  SimpleImputer(strategy="median") -> RandomForestClassifier(n_estimators=300, max_depth=20, min_samples_leaf=1, random_state=42)

Evaluation protocol:
  - Stratified 80/20 train/test split (random_state=42) -> 2,620 train / 656 test.
  - All preprocessing (median imputation, and StandardScaler for linear/SVM CV baselines)
    is fitted strictly inside training folds / training split.
  - Stratified 5-fold CV on training set for tuned RF and 7 default baseline models.
  - 30-split robustness check via StratifiedShuffleSplit(30, test_size=0.2, random_state=1).
  - Permutation importance (macro-F1 drop) and impurity feature importances on held-out test set.
  - Saves retrained model to backend/models/water_potability_model_retrained.joblib
    (does NOT overwrite the provided backend/models/water_potability_model.joblib).
  - Writes computed metrics to backend/models/model_results.json.
"""

import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

SEED = 42
FEATURES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]


def build_tuned_pipeline(seed=SEED):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=20,
                    min_samples_leaf=1,
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def evaluate_on_test(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    y_prob_neg = 1.0 - y_prob

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, y_pred)), 4),
        "precision_potable": round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_potable": round(float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_potable": round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc_potable": round(float(average_precision_score(y_test, y_prob)), 4),
        "pr_auc_non_potable": round(float(average_precision_score(1 - y_test, y_prob_neg)), 4),
        "brier_score": round(float(brier_score_loss(y_test, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        },
    }


def compute_cv_table(X_train, y_train):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {
        "acc": "accuracy",
        "bal_acc": "balanced_accuracy",
        "macro_f1": "f1_macro",
    }

    candidates = [
        (
            "Random Forest (tuned)",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=300,
                            max_depth=20,
                            min_samples_leaf=1,
                            random_state=SEED,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        ),
        (
            "Random Forest (default)",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("model", RandomForestClassifier(random_state=SEED, n_jobs=-1)),
                ]
            ),
        ),
        (
            "Extra Trees (default)",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("model", ExtraTreesClassifier(random_state=SEED, n_jobs=-1)),
                ]
            ),
        ),
        (
            "SVM-RBF (default)",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", SVC(random_state=SEED)),
                ]
            ),
        ),
        (
            "Decision Tree (default)",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("model", DecisionTreeClassifier(random_state=SEED)),
                ]
            ),
        ),
        (
            "Gradient Boosting (default)",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("model", GradientBoostingClassifier(random_state=SEED)),
                ]
            ),
        ),
        (
            "Logistic Regression (default)",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
                ]
            ),
        ),
        (
            "Dummy (majority class)",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("model", DummyClassifier(strategy="most_frequent")),
                ]
            ),
        ),
    ]

    cv_table = []
    for name, pipe in candidates:
        res = cross_validate(pipe, X_train, y_train, cv=skf, scoring=scoring, n_jobs=1)
        row = {
            "model": name,
            "accuracy_mean": round(float(np.mean(res["test_acc"])), 4),
            "accuracy_std": round(float(np.std(res["test_acc"])), 4),
            "balanced_accuracy_mean": round(float(np.mean(res["test_bal_acc"])), 4),
            "balanced_accuracy_std": round(float(np.std(res["test_bal_acc"])), 4),
            "macro_f1_mean": round(float(np.mean(res["test_macro_f1"])), 4),
            "macro_f1_std": round(float(np.std(res["test_macro_f1"])), 4),
        }
        cv_table.append(row)
        print(
            f"  5-fold CV | {name:30s} | acc {row['accuracy_mean']:.3f}+/-{row['accuracy_std']:.3f} | "
            f"bal-acc {row['balanced_accuracy_mean']:.3f}+/-{row['balanced_accuracy_std']:.3f} | "
            f"macro-F1 {row['macro_f1_mean']:.3f}+/-{row['macro_f1_std']:.3f}"
        )
    return cv_table


def compute_30_split_robustness(X, y):
    sss = StratifiedShuffleSplit(n_splits=30, test_size=0.2, random_state=1)
    accs, bal_accs, aucs = [], [], []
    for tr_idx, te_idx in sss.split(X, y):
        pipe = build_tuned_pipeline(SEED)
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        pred = pipe.predict(X.iloc[te_idx])
        prob = pipe.predict_proba(X.iloc[te_idx])[:, 1]
        accs.append(accuracy_score(y[te_idx], pred))
        bal_accs.append(balanced_accuracy_score(y[te_idx], pred))
        aucs.append(roc_auc_score(y[te_idx], prob))
    return {
        "n_splits": 30,
        "test_size": 0.2,
        "random_state": 1,
        "accuracy_mean": round(float(np.mean(accs)), 4),
        "accuracy_std": round(float(np.std(accs)), 4),
        "balanced_accuracy_mean": round(float(np.mean(bal_accs)), 4),
        "balanced_accuracy_std": round(float(np.std(bal_accs)), 4),
        "roc_auc_mean": round(float(np.mean(aucs)), 4),
        "roc_auc_std": round(float(np.std(aucs)), 4),
    }


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(here, "data", "water_potability.csv")
    models_dir = os.path.join(here, "models")
    os.makedirs(models_dir, exist_ok=True)

    df = pd.read_csv(data_path, encoding="utf-8-sig")
    X = df[FEATURES].copy()
    y = df["Potability"].values.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    print(f"Dataset: {len(df)} rows | Train: {len(X_train)} | Test: {len(X_test)}")

    # 1. Fit tuned pipeline on training split
    retrained_pipe = build_tuned_pipeline(SEED)
    retrained_pipe.fit(X_train, y_train)

    retrained_path = os.path.join(models_dir, "water_potability_model_retrained.joblib")
    joblib.dump(retrained_pipe, retrained_path)
    print(f"Saved retrained pipeline to {retrained_path}")

    # 2. Evaluate retrained model on held-out test set
    test_metrics = evaluate_on_test(retrained_pipe, X_test, y_test)
    print(f"Retrained test accuracy: {test_metrics['accuracy']:.4f} | ROC-AUC: {test_metrics['roc_auc']:.4f}")

    # 3. Verify against provided joblib model
    provided_path = os.path.join(models_dir, "water_potability_model.joblib")
    provided_metrics = None
    if os.path.exists(provided_path):
        provided_pipe = joblib.load(provided_path)
        provided_metrics = evaluate_on_test(provided_pipe, X_test, y_test)
        print(f"Provided  test accuracy: {provided_metrics['accuracy']:.4f} | ROC-AUC: {provided_metrics['roc_auc']:.4f}")
        assert abs(provided_metrics["accuracy"] - 0.6601) <= 0.005, (
            f"Provided model accuracy mismatch: {provided_metrics['accuracy']}"
        )
        assert abs(provided_metrics["roc_auc"] - 0.6631) <= 0.005, (
            f"Provided model ROC-AUC mismatch: {provided_metrics['roc_auc']}"
        )

    assert abs(test_metrics["accuracy"] - 0.6601) <= 0.005, (
        f"Retrained accuracy mismatch: {test_metrics['accuracy']}"
    )
    assert abs(test_metrics["roc_auc"] - 0.6631) <= 0.005, (
        f"Retrained ROC-AUC mismatch: {test_metrics['roc_auc']}"
    )

    # 4. Majority-class baseline on test set
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    y_dummy = dummy.predict(X_test)
    baseline_metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_dummy)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, y_dummy)), 4),
        "macro_f1": round(float(f1_score(y_test, y_dummy, average="macro", zero_division=0)), 4),
    }

    # 5. Stratified 5-fold CV on training set
    print("Running 5-fold stratified CV on training set...")
    cv_table = compute_cv_table(X_train, y_train)

    # 6. 30-split robustness
    print("Running 30-split StratifiedShuffleSplit robustness check...")
    robustness = compute_30_split_robustness(X, y)
    print(
        f"30-split: acc {robustness['accuracy_mean']:.3f}+/-{robustness['accuracy_std']:.3f} | "
        f"bal-acc {robustness['balanced_accuracy_mean']:.3f}+/-{robustness['balanced_accuracy_std']:.3f} | "
        f"AUC {robustness['roc_auc_mean']:.3f}+/-{robustness['roc_auc_std']:.3f}"
    )

    # 7. Permutation importance on test set (drop in macro-F1)
    perm = permutation_importance(
        retrained_pipe,
        X_test,
        y_test,
        scoring="f1_macro",
        n_repeats=10,
        random_state=SEED,
        n_jobs=1,
    )
    perm_importance = []
    for i, feat in enumerate(FEATURES):
        perm_importance.append(
            {
                "feature": feat,
                "importance_mean": round(float(perm.importances_mean[i]), 4),
                "importance_std": round(float(perm.importances_std[i]), 4),
            }
        )
    perm_importance.sort(key=lambda x: x["importance_mean"], reverse=True)

    # 8. Impurity feature importances
    rf_model = retrained_pipe.named_steps["model"]
    impurity_fi = {
        feat: round(float(val), 4)
        for feat, val in zip(FEATURES, rf_model.feature_importances_)
    }
    impurity_fi = dict(sorted(impurity_fi.items(), key=lambda kv: kv[1], reverse=True))

    results = {
        "model_name": "Random Forest Pipeline (SimpleImputer[median] + RandomForestClassifier)",
        "hyperparameters": {
            "imputer_strategy": "median",
            "n_estimators": 300,
            "max_depth": 20,
            "min_samples_leaf": 1,
            "random_state": SEED,
        },
        "features": FEATURES,
        "n_total": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "class_balance_total": {
            "non_potable": int((y == 0).sum()),
            "potable": int((y == 1).sum()),
        },
        "sklearn_version": sklearn.__version__,
        "seed": SEED,
        "test_metrics": test_metrics,
        "provided_model_test_metrics": provided_metrics,
        "majority_baseline": baseline_metrics,
        "cv_5fold_train": cv_table,
        "robustness_30split": robustness,
        "permutation_importance_macro_f1": perm_importance,
        "impurity_feature_importance": impurity_fi,
        "protocol": (
            "Stratified 80/20 split (seed=42) -> 2,620 train / 656 test; "
            "median imputation fitted on training data only; test set evaluated once."
        ),
    }

    out_json = os.path.join(models_dir, "model_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
