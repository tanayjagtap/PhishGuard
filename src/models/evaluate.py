"""Phase 5: Model Evaluation Report, Comparison Charts, and XAI Verification.

Loads the trained pipeline artifact (models/phishguard_pipeline.joblib),
the Phase 4 comparison report, and the held-out domain-grouped test split to:
1. Generate visual comparison charts (model comparison, confusion matrix,
   and feature importances) in reports/figures/.
2. Verify PhishGuardExplainer (feature importance + SHAP compatibility).
3. Save reports/phase5_evaluation_report.json for both interview review and
   the Flask Model Performance page (Phase 8).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.url_extractor import FEATURE_DESCRIPTIONS, MODEL_FEATURE_NAMES  # noqa: E402
from src.models.explainer import PhishGuardExplainer  # noqa: E402
from src.models.train import domain_grouped_split  # noqa: E402


FEATURES_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "phiusiil_url_features.csv"
MODEL_ARTIFACT_PATH = PROJECT_ROOT / "models" / "phishguard_pipeline.joblib"
PHASE4_REPORT_PATH = PROJECT_ROOT / "reports" / "phase4_model_comparison.json"
PHASE5_REPORT_PATH = PROJECT_ROOT / "reports" / "phase5_evaluation_report.json"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def plot_model_comparison(phase4_report: dict, figures_dir: Path) -> str:
    """Create grouped bar chart comparing all 5 models across key test metrics."""
    rows = []
    for m in phase4_report["models"]:
        tm = m["test_metrics"]
        rows.append(
            {
                "Model": m["model_name"],
                "Accuracy": tm["accuracy"],
                "Phishing Precision": tm["phishing_precision"],
                "Phishing Recall": tm["phishing_recall"],
                "Phishing F1": tm["phishing_f1"],
                "ROC-AUC": tm["roc_auc"],
                "PR-AUC": tm["pr_auc"],
            }
        )
    comp_df = pd.DataFrame(rows)
    melted = comp_df.melt(id_vars="Model", var_name="Metric", value_name="Score")

    sns.set_theme(style="darkgrid")
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", ax=ax)
    ax.set_ylim(0.80, 1.01)
    ax.set_title("Phase 5: Model Performance Comparison on Unseen-Domain Test Set", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.legend(loc="lower right", ncol=3, frameon=True)
    plt.xticks(rotation=12)
    fig.tight_layout()

    out_path = figures_dir / "04_model_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def plot_confusion_matrix(selected_model_entry: dict, figures_dir: Path) -> str:
    """Plot annotated confusion matrix for the winning model on the test set."""
    cm_dict = selected_model_entry["test_metrics"]["confusion_matrix"]
    matrix = np.array(
        [
            [cm_dict["true_legitimate_tn"], cm_dict["false_phishing_fp"]],
            [cm_dict["missed_phishing_fn"], cm_dict["caught_phishing_tp"]],
        ]
    )
    total = matrix.sum()
    annot = np.array(
        [
            [f"{val:,}\n({val / total:.2%})" for val in row]
            for row in matrix
        ]
    )

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        matrix,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted Legitimate", "Predicted Phishing"],
        yticklabels=["Actual Legitimate", "Actual Phishing"],
        ax=ax,
    )
    ax.set_title(
        f"Test Confusion Matrix — {selected_model_entry['model_name']}",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()

    out_path = figures_dir / "05_confusion_matrix.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def plot_feature_importance(global_importances: dict[str, float], model_name: str, figures_dir: Path) -> str:
    """Plot horizontal bar chart of ranked feature importances."""
    imp_df = (
        pd.DataFrame(
            [{"feature": k, "importance": v} for k, v in global_importances.items()]
        )
        .sort_values("importance", ascending=True)
    )

    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.barh(imp_df["feature"], imp_df["importance"], color="#3b82f6")
    ax.set_title(f"Feature Importances — {model_name}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Relative Importance (Mean Decrease in Impurity)")
    fig.tight_layout()

    out_path = figures_dir / "06_feature_importance.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def compute_global_shap_summary(
    explainer: PhishGuardExplainer,
    test_df: pd.DataFrame,
    sample_size: int = 100,
) -> dict:
    """Compute mean |SHAP| impact toward Phishing on a stratified test sample."""
    if not explainer.shap_enabled or explainer.tree_explainer is None:
        return {"shap_available": False, "sample_size": 0, "mean_abs_shap": {}}

    half = sample_size // 2
    phish_sample = test_df[test_df["label"] == 0].sample(
        n=min(half, int((test_df["label"] == 0).sum())), random_state=42
    )
    legit_sample = test_df[test_df["label"] == 1].sample(
        n=min(half, int((test_df["label"] == 1).sum())), random_state=42
    )
    sample_df = pd.concat([phish_sample, legit_sample], axis=0).reset_index(drop=True)
    X_sample = sample_df[explainer.feature_names]

    try:
        try:
            shap_vals = explainer.tree_explainer.shap_values(
                X_sample, check_additivity=False, approximate=True
            )
        except TypeError:
            shap_vals = explainer.tree_explainer.shap_values(X_sample)
        if isinstance(shap_vals, list):
            arr = np.asarray(shap_vals[explainer.phishing_class_idx], dtype=float)
        else:
            arr_all = np.asarray(shap_vals, dtype=float)
            arr = arr_all[:, :, explainer.phishing_class_idx] if arr_all.ndim == 3 else arr_all

        mean_abs = np.mean(np.abs(arr), axis=0)
        ranked = sorted(
            zip(explainer.feature_names, mean_abs),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        return {
            "shap_available": True,
            "sample_size": int(len(sample_df)),
            "mean_abs_shap": {name: round(float(val), 5) for name, val in ranked},
        }
    except Exception as exc:
        return {"shap_available": False, "sample_size": 0, "error": str(exc), "mean_abs_shap": {}}


def run_phase5(
    features_csv: Path,
    model_path: Path,
    phase4_path: Path,
    report_path: Path,
    figures_dir: Path,
) -> dict:
    """Execute Phase 5 evaluation chart generation and explainability verification."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Model artifact not found at {model_path}. Run Phase 4 train.py first.")
    if not phase4_path.is_file():
        raise FileNotFoundError(f"Phase 4 report not found at {phase4_path}. Run Phase 4 train.py first.")
    if not features_csv.is_file():
        raise FileNotFoundError(f"Feature CSV not found at {features_csv}. Run Phase 3 first.")

    artifact = joblib.load(model_path)
    phase4_report = json.loads(phase4_path.read_text(encoding="utf-8"))
    selected_name = phase4_report["selected_model"]
    selected_entry = next(m for m in phase4_report["models"] if m["model_name"] == selected_name)

    df = pd.read_csv(features_csv)
    _, _, test_df = domain_grouped_split(df)

    explainer = PhishGuardExplainer(artifact["pipeline"], artifact["feature_names"])

    figures_dir.mkdir(parents=True, exist_ok=True)
    comp_chart = plot_model_comparison(phase4_report, figures_dir)
    cm_chart = plot_confusion_matrix(selected_entry, figures_dir)
    fi_chart = plot_feature_importance(explainer.global_importances, selected_name, figures_dir)

    print("Computing SHAP global feature attribution summary on stratified test sample...")
    shap_summary = compute_global_shap_summary(explainer, test_df, sample_size=100)

    ranked_importances = [
        {
            "feature": name,
            "importance": imp,
            "description": FEATURE_DESCRIPTIONS.get(name, ""),
        }
        for name, imp in sorted(
            explainer.global_importances.items(),
            key=lambda item: item[1],
            reverse=True,
        )
    ]

    report = {
        "selected_model": selected_name,
        "best_params": artifact.get("best_params", {}),
        "trained_at_utc": artifact.get("trained_at_utc"),
        "test_metrics": selected_entry["test_metrics"],
        "all_models_test_summary": [
            {"model_name": m["model_name"], **m["test_metrics"]}
            for m in phase4_report["models"]
        ],
        "ranked_feature_importances": ranked_importances,
        "shap_global_summary": shap_summary,
        "charts": {
            "model_comparison": comp_chart,
            "confusion_matrix": cm_chart,
            "feature_importance": fi_chart,
        },
        "error_analysis_notes": {
            "false_positive_meaning": (
                "A legitimate URL flagged as Phishing. Causes user friction or unnecessary blocking."
            ),
            "false_negative_meaning": (
                "A phishing URL predicted as Legitimate. Carries high security risk (potential credential theft)."
            ),
            "recall_precision_tradeoff": (
                f"PhishGuard prioritizes high Phishing Recall ({selected_entry['test_metrics']['phishing_recall']:.2%} on test) "
                f"while maintaining high precision ({selected_entry['test_metrics']['phishing_precision']:.2%}), "
                "using transparent risk levels and feature explanations so users can inspect borderline alerts."
            ),
        },
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Phase 5 Evaluation & Explainability Summary ===")
    print(f"Selected Model: {selected_name}")
    print(f"SHAP TreeExplainer active: {shap_summary.get('shap_available', False)}")
    print("Top 8 Global Feature Importances:")
    for item in ranked_importances[:8]:
        print(f"  - {item['feature']:<24} {item['importance']:.4f}")
    print(f"Saved evaluation report to: {report_path}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PhishGuard Phase 5 evaluation and XAI.")
    parser.add_argument("--features-csv", type=Path, default=FEATURES_CSV_PATH)
    parser.add_argument("--model-path", type=Path, default=MODEL_ARTIFACT_PATH)
    parser.add_argument("--phase4-report", type=Path, default=PHASE4_REPORT_PATH)
    parser.add_argument("--report-path", type=Path, default=PHASE5_REPORT_PATH)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()

    try:
        run_phase5(
            args.features_csv,
            args.model_path,
            args.phase4_report,
            args.report_path,
            args.figures_dir,
        )
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
