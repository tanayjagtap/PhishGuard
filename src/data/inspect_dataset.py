"""Phase 1: Dataset download and structural inspection for the PhiUSIIL Phishing URL Dataset.

This script inspects the raw CSV dataset without training any model yet. It reports:
- Shape (rows and columns)
- Exact column names and data types
- Missing value counts and duplicate records
- Target label distribution (confirming 1 = Legitimate, 0 = Phishing)
- Sample values for initial feature classification (URL-only vs. webpage-derived)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_CSV_PATH = DEFAULT_RAW_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "phase1_dataset_inspection.json"
UCI_DATASET_ID = 967
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"


def download_phiusiil_dataset(output_path: Path) -> Path:
    """Download the PhiUSIIL dataset ZIP from UCI with a live progress bar."""
    import requests
    from tqdm import tqdm

    output_path.parent.mkdir(parents=True, exist_ok=True)
    zip_path = output_path.parent / "phiusiil_phishing_url_dataset.zip"

    print(f"Downloading PhiUSIIL dataset from UCI:\n  {UCI_ZIP_URL}")
    try:
        with requests.get(UCI_ZIP_URL, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            total_bytes = int(response.headers.get("content-length", 0))
            with open(zip_path, "wb") as f, tqdm(
                total=total_bytes,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc="PhiUSIIL ZIP",
            ) as progress:
                for chunk in response.iter_content(chunk_size=1024 * 64):
                    if chunk:
                        f.write(chunk)
                        progress.update(len(chunk))

        print("Extracting CSV from ZIP archive...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_members = [name for name in zf.namelist() if name.lower().endswith(".csv")]
            if not csv_members:
                raise RuntimeError("No CSV file found inside the downloaded UCI ZIP archive.")
            target_member = csv_members[0]
            with zf.open(target_member) as src, open(output_path, "wb") as dst:
                dst.write(src.read())

        zip_path.unlink(missing_ok=True)
        print(f"Saved dataset to: {output_path}")
        return output_path
    except Exception as zip_exc:
        print(f"Direct ZIP download failed ({zip_exc}). Falling back to ucimlrepo...")
        try:
            from ucimlrepo import fetch_ucirepo
            import pandas as pd
        except ImportError as import_exc:
            raise RuntimeError(
                "Both direct ZIP download and ucimlrepo failed. "
                "Please download the dataset manually from UCI and place the CSV in data/raw/."
            ) from import_exc

        dataset = fetch_ucirepo(id=UCI_DATASET_ID)
        combined_df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
        combined_df.to_csv(output_path, index=False)
        print(f"Saved dataset to: {output_path}")
        return output_path


def find_csv_file(raw_dir: Path, explicit_path: str | None) -> Path:
    """Locate the dataset CSV either from --csv-path or inside data/raw/."""
    if explicit_path:
        candidate = Path(explicit_path)
        if not candidate.is_file():
            raise FileNotFoundError(f"CSV file not found: {candidate}")
        return candidate

    if DEFAULT_CSV_PATH.is_file():
        return DEFAULT_CSV_PATH

    csv_files = sorted(raw_dir.glob("*.csv"))
    if csv_files:
        return csv_files[0]

    raise FileNotFoundError(
        f"No CSV file found in {raw_dir}. "
        "Download PhiUSIIL_Phishing_URL_Dataset.csv from UCI "
        "(https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset) "
        f"and place it in {raw_dir}, or re-run with --download."
    )


def inspect_dataset(csv_path: Path, report_path: Path) -> dict:
    """Load the CSV and compute structural statistics for Phase 1 verification."""
    import pandas as pd

    print(f"Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    rows, cols = df.shape
    missing_counts = df.isnull().sum().to_dict()
    total_missing = int(df.isnull().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    # Check target column ('label' in PhiUSIIL, or fallback to case-insensitive match)
    target_col = None
    for col in df.columns:
        if col.lower() == "label":
            target_col = col
            break

    target_distribution = {}
    if target_col is not None:
        value_counts = df[target_col].value_counts(dropna=False)
        for key, count in value_counts.items():
            pct = (int(count) / rows) * 100.0 if rows > 0 else 0.0
            target_distribution[str(key)] = {
                "count": int(count),
                "percentage": round(pct, 2),
            }

    duplicate_urls = None
    for col in df.columns:
        if col.lower() == "url":
            duplicate_urls = int(df[col].duplicated().sum())
            break

    column_details = []
    for col in df.columns:
        sample_val = df[col].dropna().iloc[0] if not df[col].dropna().empty else None
        column_details.append(
            {
                "name": col,
                "dtype": str(df[col].dtype),
                "missing": int(missing_counts[col]),
                "nunique": int(df[col].nunique(dropna=True)),
                "sample": str(sample_val)[:120] if sample_val is not None else None,
            }
        )

    summary = {
        "csv_path": str(csv_path),
        "shape": {"rows": rows, "columns": cols},
        "total_missing_values": total_missing,
        "duplicate_rows": duplicate_rows,
        "duplicate_urls": duplicate_urls,
        "target_column": target_col,
        "target_distribution": target_distribution,
        "columns": column_details,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Console summary
    print("\n=== Phase 1: PhiUSIIL Dataset Inspection ===")
    print(f"Shape: {rows:,} rows x {cols} columns")
    print(f"Total missing values: {total_missing}")
    print(f"Duplicate full rows: {duplicate_rows:,}")
    if duplicate_urls is not None:
        print(f"Duplicate URL strings: {duplicate_urls:,}")

    if target_col:
        print(f"\nTarget column: '{target_col}' (1 = Legitimate, 0 = Phishing)")
        for label_val, stats in target_distribution.items():
            meaning = "Legitimate" if label_val == "1" else "Phishing" if label_val == "0" else "Unknown"
            print(f"  Label {label_val} ({meaning}): {stats['count']:,} ({stats['percentage']}%)")
    else:
        print("\nWarning: Could not auto-detect a 'label' target column.")

    print("\nColumns overview:")
    for item in column_details:
        print(
            f"  - {item['name']:<28} dtype={item['dtype']:<10} "
            f"missing={item['missing']:<5} unique={item['nunique']:<8} sample={item['sample']}"
        )

    print(f"\nSaved inspection report to: {report_path}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect the PhiUSIIL Phishing URL Dataset for PhishGuard Phase 1."
    )
    parser.add_argument(
        "--csv-path",
        type=str,
        default=None,
        help="Optional explicit path to the PhiUSIIL CSV file.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the dataset from UCI ML Repository (ID 967) into data/raw/.",
    )
    args = parser.parse_args()

    try:
        if args.download and not DEFAULT_CSV_PATH.is_file():
            csv_path = download_phiusiil_dataset(DEFAULT_CSV_PATH)
        else:
            csv_path = find_csv_file(DEFAULT_RAW_DIR, args.csv_path)
        inspect_dataset(csv_path, DEFAULT_REPORT_PATH)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
