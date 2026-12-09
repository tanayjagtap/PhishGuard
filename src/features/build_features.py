"""Phase 3: Build URL-only feature matrix from the cleaned PhiUSIIL dataset.

Reads data/processed/phiusiil_cleaned_urls.csv, runs extract_features_batch()
using the exact same offline extractor used during live prediction, verifies zero
missing or infinite values, and writes data/processed/phiusiil_url_features.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.url_extractor import (  # noqa: E402
    ALL_EXTRACTED_NAMES,
    FEATURE_DESCRIPTIONS,
    MODEL_FEATURE_NAMES,
    extract_features_batch,
)


CLEANED_URLS_PATH = PROJECT_ROOT / "data" / "processed" / "phiusiil_cleaned_urls.csv"
FEATURES_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "phiusiil_url_features.csv"
PHASE3_REPORT_PATH = PROJECT_ROOT / "reports" / "phase3_feature_summary.json"


def build_feature_dataset(
    cleaned_csv: Path,
    output_csv: Path,
    report_path: Path,
) -> dict:
    """Extract offline URL-only features for every cleaned URL and save to disk."""
    if not cleaned_csv.is_file():
        raise FileNotFoundError(
            f"Cleaned URL dataset not found at {cleaned_csv}. Run Phase 2 preprocess.py first."
        )

    print(f"Loading cleaned URLs from: {cleaned_csv}")
    df = pd.read_csv(cleaned_csv)

    t0 = time.perf_counter()
    print(f"Extracting {len(ALL_EXTRACTED_NAMES)} URL-only features ({len(MODEL_FEATURE_NAMES)} de-biased ML features) for {len(df):,} URLs...")
    X = extract_features_batch(df["URL"].tolist(), columns=ALL_EXTRACTED_NAMES)
    elapsed_sec = round(time.perf_counter() - t0, 2)

    # Sanity checks: no NaNs or infinite values
    nan_count = int(X.isna().sum().sum())
    inf_count = int(np.isinf(X.to_numpy(dtype=float)).sum())
    if nan_count > 0 or inf_count > 0:
        raise RuntimeError(f"Feature matrix contains invalid values (NaNs={nan_count}, Infs={inf_count}).")

    # Combine Domain (for Phase 4 group splitting), label, and extracted features
    out_df = pd.concat([df[["Domain", "label"]].reset_index(drop=True), X.reset_index(drop=True)], axis=1)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    print(f"Saved feature dataset ({out_df.shape[0]:,} rows x {out_df.shape[1]} cols) to: {output_csv}")

    mean_by_label = out_df.groupby("label")[list(MODEL_FEATURE_NAMES)].mean().round(4).to_dict(orient="index")
    summary = {
        "rows": int(len(out_df)),
        "feature_count": len(MODEL_FEATURE_NAMES),
        "feature_names": list(MODEL_FEATURE_NAMES),
        "descriptive_feature_count": len(ALL_EXTRACTED_NAMES),
        "feature_descriptions": FEATURE_DESCRIPTIONS,
        "extraction_seconds": elapsed_sec,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "feature_means_by_label": {str(k): v for k, v in mean_by_label.items()},
        "output_csv": str(output_csv),
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Phase 3 feature summary to: {report_path}")
    print(f"Completed offline extraction in {elapsed_sec}s with 0 NaNs and 0 Infs.")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build PhishGuard Phase 3 URL-only features.")
    parser.add_argument("--cleaned-csv", type=Path, default=CLEANED_URLS_PATH)
    parser.add_argument("--output-csv", type=Path, default=FEATURES_OUTPUT_PATH)
    parser.add_argument("--report-path", type=Path, default=PHASE3_REPORT_PATH)
    args = parser.parse_args()

    try:
        build_feature_dataset(args.cleaned_csv, args.output_csv, args.report_path)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
