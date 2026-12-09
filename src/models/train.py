"""Phase 4: Model Training, Domain-Aware Splitting, Tuning, and Comparison.

Trains and compares 5 algorithms on the 24 offline URL-only features:
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (LinearSVC + probability calibration for 235k-row scale)
5. XGBoost

Key ML Engineering Practices:
- Reproducible random seed (RANDOM_STATE = 42).
- Domain-grouped stratified split (StratifiedGroupKFold) -> 60% train / 20% val / 20% test
  so the exact same Domain never appears across splits.
- Positive threat class for security metrics is Phishing (label == 0).
- Model selection prioritizes Phishing Recall alongside Phishing F1 and PR-AUC,
  not Accuracy alone.
- Saves the winning scikit-learn Pipeline + metadata to models/phishguard_pipeline.joblib.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.url_extractor import MODEL_FEATURE_NAMES  # noqa: E402


FEATURES_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "phiusiil_url_features.csv"
MODEL_OUTPUT_PATH = PROJECT_ROOT / "models" / "phishguard_pipeline.joblib"
COMPARISON_REPORT_PATH = PROJECT_ROOT / "reports" / "phase4_model_comparison.json"

RANDOM_STATE = 42
PHISHING_LABEL = 0
LEGITIMATE_LABEL = 1


def domain_grouped_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset into 60% train / 20% val / 20% test with zero Domain overlap."""
    y = df["label"].to_numpy()
    groups = df["Domain"].astype(str).to_numpy()

    # 80% train+val, 20% held-out test
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_val_idx, test_idx = next(outer_cv.split(df, y, groups))

    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Split 80% train_val into 75% train (60% overall) and 25% val (20% overall)
    inner_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    train_idx, val_idx = next(
        inner_cv.split(
            train_val_df,
            train_val_df["label"].to_numpy(),
            train_val_df["Domain"].astype(str).to_numpy(),
        )
    )
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

    # Assert zero domain leakage across all three splits
    train_domains = set(train_df["Domain"])
    val_domains = set(val_df["Domain"])
    test_domains = set(test_df["Domain"])
    assert train_domains.isdisjoint(test_domains), "Domain overlap between train and test!"
    assert val_domains.isdisjoint(test_domains), "Domain overlap between val and test!"
    assert train_domains.isdisjoint(val_domains), "Domain overlap between train and val!"

    return train_df, val_df, test_df


def evaluate_phishing_metrics(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y_true_raw: np.ndarray,
) -> dict:
    """Compute security-oriented metrics treating Phishing (label == 0) as positive class."""
    y_pred_raw = pipeline.predict(X)
    proba = pipeline.predict_proba(X)

    # Dynamically locate Phishing class (0) probability column
    classes = list(pipeline.classes_)
    phish_col_idx = classes.index(PHISHING_LABEL)
    phish_prob = proba[:, phish_col_idx]

    # Binary phishing-positive arrays (1 = Phishing, 0 = Legitimate) for clear metrics
    y_true_phish = (y_true_raw == PHISHING_LABEL).astype(int)
    y_pred_phish = (y_pred_raw == PHISHING_LABEL).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_phish, y_pred_phish, labels=[0, 1]).ravel()

    return {
        "accuracy": round(float(accuracy_score(y_true_phish, y_pred_phish)), 4),
        "phishing_precision": round(float(precision_score(y_true_phish, y_pred_phish, zero_division=0)), 4),
        "phishing_recall": round(float(recall_score(y_true_phish, y_pred_phish, zero_division=0)), 4),
        "phishing_f1": round(float(f1_score(y_true_phish, y_pred_phish, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true_phish, phish_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true_phish, phish_prob)), 4),
        "confusion_matrix": {
            "true_legitimate_tn": int(tn),
            "false_phishing_fp": int(fp),
            "missed_phishing_fn": int(fn),
            "caught_phishing_tp": int(tp),
        },
    }


def _candidate_configs() -> dict[str, list[dict]]:
    """Define focused hyperparameter grids for validation-set tuning."""
    configs: dict[str, list[dict]] = {
        "Logistic Regression": [
            {"C": 0.1},
            {"C": 1.0},
            {"C": 5.0},
        ],
        "Decision Tree": [
            {"max_depth": 8, "min_samples_leaf": 20},
            {"max_depth": 12, "min_samples_leaf": 10},
            {"max_depth": 18, "min_samples_leaf": 5},
        ],
        "Random Forest": [
            {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 5},
            {"n_estimators": 150, "max_depth": 18, "min_samples_leaf": 2},
            {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2},
        ],
        "Support Vector Machine": [
            {"C": 0.1},
            {"C": 1.0},
            {"C": 5.0},
        ],
    }
    if XGBOOST_AVAILABLE:
        configs["XGBoost"] = [
            {"n_estimators": 150, "max_depth": 5, "learning_rate": 0.1},
            {"n_estimators": 250, "max_depth": 6, "learning_rate": 0.1},
            {"n_estimators": 300, "max_depth": 8, "learning_rate": 0.08},
        ]
    return configs


def _build_pipeline(model_name: str, params: dict) -> Pipeline:
    """Construct a scikit-learn Pipeline for a given algorithm and hyperparameters."""
    if model_name == "Logistic Regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=params["C"],
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

    if model_name == "Decision Tree":
        return Pipeline(
            [
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=params["max_depth"],
                        min_samples_leaf=params["min_samples_leaf"],
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                )
            ]
        )

    if model_name == "Random Forest":
        return Pipeline(
            [
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=params["n_estimators"],
                        max_depth=params["max_depth"],
                        min_samples_leaf=params["min_samples_leaf"],
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                )
            ]
        )

    if model_name == "Support Vector Machine":
        base_svm = LinearSVC(
            C=params["C"],
            class_weight="balanced",
            random_state=RANDOM_STATE,
            max_iter=3000,
        )
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", CalibratedClassifierCV(base_svm, cv=3, method="sigmoid")),
            ]
        )

    if model_name == "XGBoost":
        return Pipeline(
            [
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=params["n_estimators"],
                        max_depth=params["max_depth"],
                        learning_rate=params["learning_rate"],
                        subsample=0.85,
                        colsample_bytree=0.85,
                        tree_method="hist",
                        eval_metric="logloss",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                )
            ]
        )

    raise ValueError(f"Unsupported model name: {model_name}")


def _selection_score(metrics: dict) -> float:
    """Rank models prioritizing Phishing Recall while protecting Precision (F1 + PR-AUC)."""
    return (
        0.40 * metrics["phishing_recall"]
        + 0.35 * metrics["phishing_f1"]
        + 0.25 * metrics["pr_auc"]
    )


def train_and_compare(
    features_csv: Path,
    model_output_path: Path,
    report_path: Path,
) -> dict:
    """Run end-to-end Phase 4 tuning, comparison, and model artifact persistence."""
    if not features_csv.is_file():
        raise FileNotFoundError(
            f"Feature dataset not found at {features_csv}. Run Phase 3 build_features.py first."
        )

    print(f"Loading feature dataset from: {features_csv}")
    df = pd.read_csv(features_csv)

    feature_cols = list(MODEL_FEATURE_NAMES)
    missing_cols = [c for c in feature_cols + ["Domain", "label"] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns in feature dataset: {missing_cols}")

    print("Performing domain-grouped stratified split (60% train / 20% val / 20% test)...")
    train_df, val_df, test_df = domain_grouped_split(df)

    X_train, y_train = train_df[feature_cols], train_df["label"].to_numpy()
    X_val, y_val = val_df[feature_cols], val_df["label"].to_numpy()
    X_test, y_test = test_df[feature_cols], test_df["label"].to_numpy()

    print(
        f"Split sizes -> Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}"
    )

    candidate_grid = _candidate_configs()
    model_results: list[dict] = []
    trained_pipelines: dict[str, Pipeline] = {}

    for model_name, param_list in candidate_grid.items():
        print(f"\nTuning {model_name} ({len(param_list)} configurations)...")
        best_val_score = -1.0
        best_val_metrics = None
        best_params = None
        best_pipeline = None
        t0 = time.perf_counter()

        for params in param_list:
            pipe = _build_pipeline(model_name, params)
            pipe.fit(X_train, y_train)
            val_metrics = evaluate_phishing_metrics(pipe, X_val, y_val)
            score = _selection_score(val_metrics)
            if score > best_val_score:
                best_val_score = score
                best_val_metrics = val_metrics
                best_params = params
                best_pipeline = pipe

        train_seconds = round(time.perf_counter() - t0, 2)
        test_metrics = evaluate_phishing_metrics(best_pipeline, X_test, y_test)
        trained_pipelines[model_name] = best_pipeline

        entry = {
            "model_name": model_name,
            "best_params": best_params,
            "tuning_seconds": train_seconds,
            "validation_metrics": best_val_metrics,
            "test_metrics": test_metrics,
            "selection_score_val": round(best_val_score, 4),
            "selection_score_test": round(_selection_score(test_metrics), 4),
        }
        model_results.append(entry)
        print(
            f"  Best params: {best_params} | Test Acc={test_metrics['accuracy']:.4f}, "
            f"Phishing Recall={test_metrics['phishing_recall']:.4f}, "
            f"Phishing Prec={test_metrics['phishing_precision']:.4f}, "
            f"F1={test_metrics['phishing_f1']:.4f}, "
            f"ROC-AUC={test_metrics['roc_auc']:.4f}, PR-AUC={test_metrics['pr_auc']:.4f}"
        )

    # Select winner based on validation selection score (no test-set leakage in selection!)
    best_entry = max(model_results, key=lambda item: item["selection_score_val"])
    winner_name = best_entry["model_name"]
    winner_pipeline = trained_pipelines[winner_name]

    # Persist winning pipeline alongside strict metadata contract
    artifact = {
        "pipeline": winner_pipeline,
        "model_name": winner_name,
        "best_params": best_entry["best_params"],
        "feature_names": feature_cols,
        "label_mapping": {"phishing": PHISHING_LABEL, "legitimate": LEGITIMATE_LABEL},
        "test_metrics": best_entry["test_metrics"],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
    }
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_output_path)

    report = {
        "dataset_splits": {
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_phishing_pct": round(float((y_train == PHISHING_LABEL).mean() * 100), 2),
            "val_phishing_pct": round(float((y_val == PHISHING_LABEL).mean() * 100), 2),
            "test_phishing_pct": round(float((y_test == PHISHING_LABEL).mean() * 100), 2),
            "domain_overlap_verified_zero": True,
        },
        "feature_count": len(feature_cols),
        "feature_names": feature_cols,
        "selection_criterion": "0.40 * phishing_recall + 0.35 * phishing_f1 + 0.25 * pr_auc (selected on validation split)",
        "selected_model": winner_name,
        "model_artifact_path": str(model_output_path),
        "models": model_results,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSelected Final Model: {winner_name}")
    print(f"Saved model artifact to: {model_output_path}")
    print(f"Saved comparison report to: {report_path}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and compare PhishGuard Phase 4 models.")
    parser.add_argument("--features-csv", type=Path, default=FEATURES_CSV_PATH)
    parser.add_argument("--model-output", type=Path, default=MODEL_OUTPUT_PATH)
    parser.add_argument("--report-path", type=Path, default=COMPARISON_REPORT_PATH)
    args = parser.parse_args()

    try:
        train_and_compare(args.features_csv, args.model_output, args.report_path)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
