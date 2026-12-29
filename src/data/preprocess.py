"""Phase 2: Exploratory Data Analysis (EDA) and Preprocessing for PhiUSIIL.

This module:
1. Loads the raw PhiUSIIL dataset from data/raw/PhiUSIIL_Phishing_URL_Dataset.csv.
2. Classifies every column into:
   - Identifier / raw text columns (FILENAME, URL, Domain, TLD, Title)
   - Webpage / HTML-derived columns (unavailable offline without fetching the page)
   - Corpus-dependent reference columns (URLSimilarityIndex, TLDLegitimateProb, URLCharProb)
   - Intrinsic URL numeric columns (used for Phase 2 EDA only)
3. Cleans the dataset (removes FILENAME if present, strips whitespace, removes empty
   or conflicting-label URLs, deduplicates identical URLs).
4. Generates EDA summary statistics (reports/phase2_eda_summary.json) and visual
   charts (reports/figures/*.png).
5. Saves the deduplicated URL dataset (URL, Domain, label) to
   data/processed/phiusiil_cleaned_urls.csv for Phase 3 feature extraction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for reliable script execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv"
SUPP_BENIGN_PATH = PROJECT_ROOT / "data" / "raw" / "benign_urls.csv"
SUPP_PHISH_PATH = PROJECT_ROOT / "data" / "raw" / "phishtank_urls.csv"
PROCESSED_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "phiusiil_cleaned_urls.csv"
EDA_REPORT_PATH = PROJECT_ROOT / "reports" / "phase2_eda_summary.json"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

MAX_URLS_PER_SUPP_DOMAIN = 30

TARGET_COLUMN = "label"

IDENTIFIER_AND_TEXT_COLS = [
    "FILENAME",
    "URL",
    "Domain",
    "TLD",
    "Title",
]

# Columns derived from fetching/parsing the webpage HTML or page text.
# Excluded from PhishGuard v1 because v1 performs offline URL-only analysis.
WEBPAGE_DERIVED_COLS = [
    "LineOfCode",
    "LargestLineLength",
    "HasTitle",
    "DomainTitleMatchScore",
    "URLTitleMatchScore",
    "HasFavicon",
    "Robots",
    "IsResponsive",
    "NoOfURLRedirect",
    "NoOfSelfRedirect",
    "HasDescription",
    "NoOfPopup",
    "NoOfiFrame",
    "HasExternalFormSubmit",
    "HasSocialNet",
    "HasSubmitButton",
    "HasHiddenFields",
    "HasPasswordField",
    "Bank",
    "Pay",
    "Crypto",
    "HasCopyrightInfo",
    "NoOfImage",
    "NoOfCSS",
    "NoOfJS",
    "NoOfSelfRef",
    "NoOfEmptyRef",
    "NoOfExternalRef",
]

# Columns derived from PhiUSIIL's external corpus / reference probability tables.
# Excluded to prevent train-serve skew and data leakage.
CORPUS_DEPENDENT_COLS = [
    "URLSimilarityIndex",
    "TLDLegitimateProb",
    "URLCharProb",
]

# Intrinsic URL features present in the raw PhiUSIIL CSV (explored during EDA).
INTRINSIC_URL_COLS = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
    "CharContinuationRate",
]


def _extract_domain_safe(url: str) -> str:
    """Extract lowercase hostname from URL string for domain-grouped splitting."""
    try:
        candidate = url if "://" in url else f"http://{url}"
        netloc = urlsplit(candidate).netloc
        return netloc.rsplit("@", 1)[-1].split(":", 1)[0].lower()
    except ValueError:
        return ""


def load_supplementary_urls(
    benign_csv: Path = SUPP_BENIGN_PATH,
    phish_csv: Path = SUPP_PHISH_PATH,
    max_per_domain: int = MAX_URLS_PER_SUPP_DOMAIN,
) -> tuple[pd.DataFrame, dict]:
    """Load optional ISCX-URL-2016 benign and PhishTank phishing URLs with domain capping."""
    frames: list[pd.DataFrame] = []
    supp_stats = {"benign_added": 0, "phishtank_added": 0, "max_urls_per_domain": max_per_domain}

    if benign_csv.is_file():
        ben_df = pd.read_csv(benign_csv, header=None, names=["URL"])
        ben_df["URL"] = ben_df["URL"].astype(str).str.strip()
        ben_df = ben_df[ben_df["URL"] != ""].drop_duplicates(subset=["URL"]).copy()
        ben_df["Domain"] = ben_df["URL"].apply(_extract_domain_safe)
        ben_df = ben_df[ben_df["Domain"] != ""].groupby("Domain", group_keys=False).head(max_per_domain)
        ben_df[TARGET_COLUMN] = 1
        supp_stats["benign_added"] = int(len(ben_df))
        frames.append(ben_df[["URL", "Domain", TARGET_COLUMN]])

    if phish_csv.is_file():
        pt_raw = pd.read_csv(phish_csv)
        url_col = "url" if "url" in pt_raw.columns else pt_raw.columns[0]
        pt_df = pd.DataFrame({"URL": pt_raw[url_col].astype(str).str.strip()})
        pt_df = pt_df[pt_df["URL"] != ""].drop_duplicates(subset=["URL"]).copy()
        pt_df["Domain"] = pt_df["URL"].apply(_extract_domain_safe)
        pt_df = pt_df[pt_df["Domain"] != ""].groupby("Domain", group_keys=False).head(max_per_domain)
        pt_df[TARGET_COLUMN] = 0
        supp_stats["phishtank_added"] = int(len(pt_df))
        frames.append(pt_df[["URL", "Domain", TARGET_COLUMN]])

    if not frames:
        return pd.DataFrame(columns=["URL", "Domain", TARGET_COLUMN]), supp_stats

    combined_supp = pd.concat(frames, ignore_index=True)
    return combined_supp, supp_stats


def clean_dataset(df: pd.DataFrame, supp_df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Clean raw PhiUSIIL (+ optional supplementary URLs) and return (cleaned_urls_df, audit)."""
    initial_rows = len(df)
    working = df.copy()

    dropped_filename = False
    if "FILENAME" in working.columns:
        working = working.drop(columns=["FILENAME"])
        dropped_filename = True

    working["URL"] = working["URL"].astype(str).str.strip()
    working["Domain"] = working["Domain"].astype(str).str.strip()
    working = working[["URL", "Domain", TARGET_COLUMN]].copy()

    if supp_df is not None and not supp_df.empty:
        working = pd.concat([working, supp_df[["URL", "Domain", TARGET_COLUMN]]], ignore_index=True)

    # Drop empty URLs if any exist
    empty_mask = working["URL"] == ""
    empty_removed = int(empty_mask.sum())
    if empty_removed > 0:
        working = working[~empty_mask].copy()

    # Detect duplicate URLs with conflicting labels (safety check against label noise)
    label_nunique_per_url = working.groupby("URL")[TARGET_COLUMN].nunique()
    conflicting_urls = label_nunique_per_url[label_nunique_per_url > 1].index
    conflicting_rows_removed = int(working["URL"].isin(conflicting_urls).sum())
    if conflicting_rows_removed > 0:
        working = working[~working["URL"].isin(conflicting_urls)].copy()

    # Deduplicate identical URL strings (keep first occurrence)
    before_dedup = len(working)
    working = working.drop_duplicates(subset=["URL"], keep="first").reset_index(drop=True)
    duplicate_urls_removed = int(before_dedup - len(working))

    cleaned_urls_df = working[["URL", "Domain", TARGET_COLUMN]].copy()

    audit = {
        "initial_phiusiil_rows": initial_rows,
        "dropped_filename_column": dropped_filename,
        "empty_urls_removed": empty_removed,
        "conflicting_label_rows_removed": conflicting_rows_removed,
        "duplicate_urls_removed": duplicate_urls_removed,
        "final_rows": len(cleaned_urls_df),
        "unique_domains_after_cleaning": int(cleaned_urls_df["Domain"].nunique()),
    }
    return cleaned_urls_df, audit


def generate_eda_charts(df_raw: pd.DataFrame, cleaned_df: pd.DataFrame, figures_dir: Path) -> list[str]:
    """Generate and save Phase 2 EDA visualizations."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="darkgrid")
    saved_files: list[str] = []

    # 1. Target Label Distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = cleaned_df[TARGET_COLUMN].value_counts().sort_index()
    labels_map = {0: "Phishing (0)", 1: "Legitimate (1)"}
    x_labels = [labels_map.get(idx, str(idx)) for idx in counts.index]
    colors = ["#ef4444", "#22c55e"]
    bars = ax.bar(x_labels, counts.values, color=colors, width=0.55)
    total = counts.sum()
    for bar, count in zip(bars, counts.values):
        pct = (count / total) * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.015,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("PhiUSIIL Target Distribution (After URL Deduplication)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Unique URLs")
    ax.set_ylim(0, max(counts.values) * 1.18)
    fig.tight_layout()
    p1 = figures_dir / "01_label_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_files.append(str(p1))

    # 2. Key URL Features by Label
    dedup_raw = df_raw.drop_duplicates(subset=["URL"], keep="first").copy()
    dedup_raw["Class"] = dedup_raw[TARGET_COLUMN].map({0: "Phishing (0)", 1: "Legitimate (1)"})

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    # Cap extreme URLLength outliers at 99th percentile for clear visual comparison
    url_len_cap = dedup_raw["URLLength"].quantile(0.99)
    sns.boxplot(
        data=dedup_raw[dedup_raw["URLLength"] <= url_len_cap],
        x="Class",
        y="URLLength",
        hue="Class",
        palette={"Phishing (0)": "#ef4444", "Legitimate (1)": "#22c55e"},
        legend=False,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("URL Length (<= 99th Percentile)")
    axes[0, 0].set_xlabel("")

    sns.boxplot(
        data=dedup_raw,
        x="Class",
        y="NoOfSubDomain",
        hue="Class",
        palette={"Phishing (0)": "#ef4444", "Legitimate (1)": "#22c55e"},
        legend=False,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Number of Subdomains")
    axes[0, 1].set_xlabel("")

    sns.boxplot(
        data=dedup_raw,
        x="Class",
        y="DegitRatioInURL",
        hue="Class",
        palette={"Phishing (0)": "#ef4444", "Legitimate (1)": "#22c55e"},
        legend=False,
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Digit Ratio in URL")
    axes[1, 0].set_xlabel("")

    https_rates = dedup_raw.groupby("Class")["IsHTTPS"].mean().mul(100).reset_index()
    sns.barplot(
        data=https_rates,
        x="Class",
        y="IsHTTPS",
        hue="Class",
        palette={"Phishing (0)": "#ef4444", "Legitimate (1)": "#22c55e"},
        legend=False,
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("HTTPS Adoption Rate (%)")
    axes[1, 1].set_ylabel("Percentage Using HTTPS (%)")
    axes[1, 1].set_xlabel("")
    axes[1, 1].set_ylim(0, 105)

    fig.suptitle("Phase 2 EDA: Intrinsic URL Feature Comparison by Class", fontsize=14, fontweight="bold")
    fig.tight_layout()
    p2 = figures_dir / "02_url_features_by_label.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_files.append(str(p2))

    # 3. Correlation Heatmap for Intrinsic URL Features
    available_url_cols = [c for c in INTRINSIC_URL_COLS if c in dedup_raw.columns] + [TARGET_COLUMN]
    corr_matrix = dedup_raw[available_url_cols].corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        center=0,
        annot=False,
        square=True,
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title("Correlation Matrix: Intrinsic URL Features vs. Target Label", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p3 = figures_dir / "03_url_feature_correlation.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_files.append(str(p3))

    return saved_files


def build_eda_summary(
    df_raw: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    cleaning_audit: dict,
    chart_paths: list[str],
) -> dict:
    """Assemble structured Phase 2 EDA summary and preprocessing decisions."""
    dedup_raw = df_raw.drop_duplicates(subset=["URL"], keep="first")

    # Feature group statistics by label
    available_intrinsic = [c for c in INTRINSIC_URL_COLS if c in dedup_raw.columns]
    grouped_means = (
        dedup_raw.groupby(TARGET_COLUMN)[available_intrinsic]
        .mean()
        .round(4)
        .to_dict(orient="index")
    )

    label_counts = cleaned_df[TARGET_COLUMN].value_counts().to_dict()
    total_clean = len(cleaned_df)
    target_dist_clean = {
        str(k): {
            "count": int(v),
            "percentage": round((int(v) / total_clean) * 100.0, 2),
        }
        for k, v in sorted(label_counts.items())
    }

    top_tlds = (
        dedup_raw["TLD"].astype(str).value_counts().head(10).to_dict()
        if "TLD" in dedup_raw.columns
        else {}
    )

    # Check correlation of excluded corpus-dependent features to justify exclusion
    corpus_corrs = {}
    for col in CORPUS_DEPENDENT_COLS:
        if col in dedup_raw.columns:
            corpus_corrs[col] = round(float(dedup_raw[col].corr(dedup_raw[TARGET_COLUMN])), 4)

    summary = {
        "raw_shape": {"rows": int(df_raw.shape[0]), "columns": int(df_raw.shape[1])},
        "cleaning_audit": cleaning_audit,
        "cleaned_target_distribution": target_dist_clean,
        "feature_categorization": {
            "identifier_and_raw_text": [c for c in IDENTIFIER_AND_TEXT_COLS if c in df_raw.columns],
            "webpage_derived_excluded": [c for c in WEBPAGE_DERIVED_COLS if c in df_raw.columns],
            "corpus_dependent_excluded": [c for c in CORPUS_DEPENDENT_COLS if c in df_raw.columns],
            "intrinsic_url_features_explored": available_intrinsic,
        },
        "excluded_corpus_feature_correlations_with_label": corpus_corrs,
        "top_10_tlds": top_tlds,
        "intrinsic_feature_means_by_label": {str(k): v for k, v in grouped_means.items()},
        "saved_charts": chart_paths,
        "processed_dataset_path": str(PROCESSED_CSV_PATH),
    }
    return summary


def run_phase2(raw_csv: Path, output_csv: Path, report_path: Path, figures_dir: Path) -> dict:
    """Execute full Phase 2 EDA and preprocessing pipeline."""
    if not raw_csv.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_csv}. Run Phase 1 inspect_dataset.py first."
        )

    print(f"Loading raw dataset: {raw_csv}")
    df_raw = pd.read_csv(raw_csv)

    supp_df, supp_stats = load_supplementary_urls()
    print(
        f"Loaded supplementary corpora -> ISCX Benign: {supp_stats['benign_added']:,} | "
        f"PhishTank: {supp_stats['phishtank_added']:,} (capped at {supp_stats['max_urls_per_domain']}/domain)"
    )

    print("Cleaning combined dataset (deduplicating URLs, checking label conflicts)...")
    cleaned_df, audit = clean_dataset(df_raw, supp_df=supp_df)
    audit["supplementary_corpora"] = supp_stats

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_csv, index=False)
    print(f"Saved cleaned URL dataset ({len(cleaned_df):,} rows) to: {output_csv}")

    print("Generating Phase 2 EDA charts...")
    chart_paths = generate_eda_charts(df_raw, cleaned_df, figures_dir)

    summary = build_eda_summary(df_raw, cleaned_df, audit, chart_paths)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Phase 2 EDA summary to: {report_path}")

    print("\n=== Phase 2 Summary ===")
    print(f"Initial PhiUSIIL rows: {audit['initial_phiusiil_rows']:,}")
    print(f"Supplementary benign rows added: {supp_stats['benign_added']:,}")
    print(f"Supplementary PhishTank rows added: {supp_stats['phishtank_added']:,}")
    print(f"Duplicate URLs removed: {audit['duplicate_urls_removed']:,}")
    print(f"Conflicting-label URL rows removed: {audit['conflicting_label_rows_removed']:,}")
    print(f"Final unique URLs: {audit['final_rows']:,}")
    print(f"Unique domains (for Phase 4 group split): {audit['unique_domains_after_cleaning']:,}")
    print(f"Webpage-derived columns excluded: {len(summary['feature_categorization']['webpage_derived_excluded'])}")
    print(f"Corpus-dependent columns excluded: {len(summary['feature_categorization']['corpus_dependent_excluded'])}")
    print("Generated charts:")
    for path in chart_paths:
        print(f"  - {path}")

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PhishGuard Phase 2 EDA & Preprocessing.")
    parser.add_argument("--raw-csv", type=Path, default=RAW_CSV_PATH)
    parser.add_argument("--output-csv", type=Path, default=PROCESSED_CSV_PATH)
    parser.add_argument("--report-path", type=Path, default=EDA_REPORT_PATH)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()

    try:
        run_phase2(args.raw_csv, args.output_csv, args.report_path, args.figures_dir)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
