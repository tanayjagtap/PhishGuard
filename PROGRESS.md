# PhishGuard Development Progress & Backtrack Log

This file records verified checkpoints for every completed phase so you can review or backtrack at any time.

---

## Checkpoint 1 — Phases 1 to 6 (Completed)

### Phase 1: Project Setup & Dataset Understanding
- Created modular folder structure (`src/`, `data/`, `models/`, `notebooks/`, `reports/`, `tests/`).
- Configured `.gitignore`, `.env.example`, and `requirements.txt`.
- Implemented `src/data/inspect_dataset.py` and downloaded PhiUSIIL (`235,795` rows × `55` columns, `0` missing values, `425` duplicate URLs, `label`: `1 = Legitimate` `57.19%`, `0 = Phishing` `42.81%`).
- Output: `reports/phase1_dataset_inspection.json`.

### Phase 2: EDA & Preprocessing
- Implemented `src/data/preprocess.py` and `notebooks/01_eda_and_preprocessing.ipynb`.
- Excluded `28` webpage/HTML-derived columns and `3` corpus-dependent columns (`URLSimilarityIndex`, `TLDLegitimateProb`, `URLCharProb`).
- Deduplicated URLs (`235,795` → `235,370` unique URLs across `220,086` unique domains).
- Outputs: `data/processed/phiusiil_cleaned_urls.csv`, `reports/phase2_eda_summary.json`, `reports/figures/01–03_*.png`.

### Phase 3: URL-Only Feature Extraction
- Implemented 100% offline `src/features/url_extractor.py` (`24` deterministic features in `FEATURE_NAMES` + strict `validate_and_normalize_url()`).
- Implemented `src/features/build_features.py` (`0` NaNs, `0` Infs in `11.4s`).
- Outputs: `data/processed/phiusiil_url_features.csv`, `reports/phase3_feature_summary.json`.

### Phase 4: Model Training & Comparison
- Implemented `src/models/train.py` with `StratifiedGroupKFold` (`60%` train `141,222` / `20%` val `47,074` / `20%` test `47,074`, zero domain overlap).
- Tuned and compared Logistic Regression, Decision Tree, Random Forest, Support Vector Machine, and XGBoost.
- Selected **Random Forest** (`Accuracy=0.9958`, `Phishing Recall=0.9914`, `Phishing Precision=0.9986`, `F1=0.9950`, `ROC-AUC=0.9976`, `PR-AUC=0.9982`).
- Outputs: `models/phishguard_pipeline.joblib` (`2.22 MB`), `reports/phase4_model_comparison.json`.

### Phase 5: Evaluation & Explainable AI (XAI)
- Implemented `src/models/explainer.py` (`PhishGuardExplainer` with SHAP `TreeExplainer` + grounded URL indicators) and `src/models/evaluate.py`.
- Outputs: `reports/phase5_evaluation_report.json`, `reports/figures/04–06_*.png`.

### Phase 6: Flask Backend, Risk Scoring & Prediction API
- Implemented `src/services/risk_scorer.py` (`0–100` transparent score: `0–75` ML component + `0–25` indicator bonus), `src/services/predictor.py`, `src/web/app.py`, and starter templates (`index.html`, `results.html`).
- Refined root trailing-slash normalization (`https://www.google.com/` → `https://www.google.com`) and punctuation thresholds.

---

## Checkpoint 2 — Phase 7: SQLite Database & Scan History (Completed)
- Created `src/database/schema.sql` (`scan_history` table with `id`, `submitted_url`, `predicted_label`, `prediction_probability`, `risk_score`, `risk_level`, `scan_timestamp` + indexes).
- Created `src/database/db.py` (`ScanHistoryRepository` with parameterized SQL queries, wildcard-escaped search, label/risk filters, dashboard aggregates, and delete/clear operations).
- Updated `src/web/app.py` to persist every scan to SQLite and expose `/api/history`, `/api/stats`, `DELETE /api/history/<id>`, and `DELETE /api/history`.
- Verified persistence, SQLi-safe search, filtering, stats, and deletion via temporary SQLite DB and Flask `test_client()`.

---

## Checkpoint 3 — Phase 8: Dark Cybersecurity UI & Visualizations (Completed)
- Created `src/web/static/css/style.css` (dark navy/charcoal theme, blue accents, accessible contrast, risk badges) and `src/web/static/js/main.js`.
- Created `base.html`, `index.html`, `results.html`, `dashboard.html`, `history.html`, `model_performance.html`, and `about.html` using Bootstrap 5 and Chart.js.
- Updated `src/web/app.py` with `/dashboard`, `/history`, `/history/delete/<id>`, `/history/clear`, `/model-performance`, and `/about`.
- Verified all 6 pages and form actions render cleanly with Flask `test_client()`.

---

## Checkpoint 4 — Phase 9: Automated Testing & Security Checks (Completed)
- Added `pytest.ini` and 4 test modules (`tests/test_url_extractor.py`, `tests/test_risk_and_model.py`, `tests/test_database.py`, `tests/test_flask_security.py`).
- Covered all required URL edge cases (normal, long, IP address, `@`, multiple subdomains, malformed, oversized, empty, dangerous schemes), risk scoring, model loading/predictions, SQLite CRUD/SQLi safety, and Flask XSS/error-disclosure checks.
- Verified with `pytest -v`: **31 passed in 15.21s**.

---

## Checkpoint 5 — Phase 10: Documentation, Deployment Prep & GitHub (Completed)
- Added production WSGI entry point (`wsgi.py`), `Procfile`, `Dockerfile`, and cross-platform WSGI dependencies (`gunicorn` for Linux, `waitress` for Windows) in `requirements.txt`.
- Updated `.gitignore` to allow `models/phishguard_pipeline.joblib` (`2.22 MB`) for zero-dataset cloud deployment while keeping raw/processed CSVs excluded.
- Created complete portfolio `README.md` covering architecture, dataset anti-leakage decisions, model metrics, database schema, installation, training, testing, and deployment.

---

## Checkpoint 6 — De-Biased Feature Engineering & Reliability Fix (Completed)
- Diagnosed PhiUSIIL collection bias empirically (`100.0%` of legitimate training URLs started with `https://www.` and `0.0%` had a path), which caused real-world false positives on bare domains (`https://amazon.in`) and legitimate deep links (`https://github.com/tanayjagtap/PhishGuard`).
- Upgraded `src/features/url_extractor.py` with `www.` canonicalization and `MODEL_FEATURE_NAMES` (19 de-biased ML features while keeping all 24 descriptive `FEATURE_NAMES` for inspection).
- Retrained all 5 models (`src/models/train.py`) and regenerated evaluation reports/charts (`src/models/evaluate.py`).
- Selected **Random Forest** (`Accuracy=0.9398`, `Phishing Precision=0.9701`, `Phishing Recall=0.8862`, `F1=0.9263`, `ROC-AUC=0.9547`, `PR-AUC=0.9521`) — generalizing cleanly to real-world URLs without any hardcoded allowlists.
## Checkpoint 7 — Multi-Corpus Retraining (PhiUSIIL + ISCX-URL-2016 + PhishTank)
- Updated `src/data/preprocess.py` to merge domain-capped (`<= 30`/domain) ISCX-URL-2016 benign URLs (`6,284`) and PhishTank phishing URLs (`14,170`) with PhiUSIIL (`235,795`) -> `255,771` deduplicated URLs across `227,866` unique domains.
- Retrained all 5 models with `StratifiedGroupKFold` (`153,462` train / `51,154` val / `51,155` test, zero domain overlap).
- Selected **Random Forest** (`n_estimators=150, max_depth=18, min_samples_leaf=2`; `Accuracy=0.9331`, `Phishing Precision=0.9635`, `Phishing Recall=0.8843`, `F1=0.9222`, `ROC-AUC=0.9547`, `PR-AUC=0.9529`; model artifact `11.47 MB`).
- Optimized SHAP `TreeExplainer` evaluation speed (`check_additivity=False`).
