# PhishGuard — Intelligent Phishing Detection & Risk Analysis System

**Live Demo:** https://phishguard-lje1.onrender.com

PhishGuard is a modular, security-focused machine learning web application that analyzes submitted URLs **100% offline** to predict whether they are **Legitimate** or **Phishing**, calculate a transparent **0–100 Risk Score**, explain suspicious URL characteristics with **SHAP**, and persist scan history in **SQLite**.

> **Important Disclaimer:** All predictions are statistical machine learning estimates derived strictly from URL structure—never a guarantee of safety or danger. PhishGuard v1 never opens or fetches untrusted websites.

---

## Problem Statement & Objectives

Phishing attacks routinely disguise malicious links using deceptive subdomains, IP-based hosts, `@` host-masking, URL shorteners, Punycode (`xn--`), and credential-luring keywords. Fetching untrusted URLs directly from a server introduces **Server-Side Request Forgery (SSRF)** and malware risks.

PhishGuard addresses this by:
1. Performing **zero-fetch offline URL parsing** and deterministic feature extraction (`24` URL-only features).
2. Training and comparing **5 supervised ML algorithms** on a domain-grouped split of the PhiUSIIL dataset without data leakage.
3. Combining ML predictions with **transparent risk scoring (`0–100`)** and **SHAP `TreeExplainer` explanations**.
4. Delivering a responsive **Flask + Bootstrap 5 + Chart.js + SQLite** cybersecurity dashboard.

---

## Features

* **Offline URL Scanner (`/`):** Validates and normalizes `http://` / `https://` URLs while blocking empty, oversized, malformed, or dangerous schemes (`javascript:`, `file:`, `data:`).
* **Explainable Scan Results (`/scan`):** Displays prediction, model confidence, `0–100` risk score (`Low`, `Medium`, `High`, `Critical`), suspicious indicator cards, and per-URL SHAP feature attributions.
* **Security Operations Dashboard (`/dashboard`):** Live KPI cards, Risk Distribution doughnut chart, Daily Scan Activity chart, and recent detections.
* **Persistent Scan History (`/history`):** Parameterized SQLite storage with URL search, prediction/risk filters, single-row deletion, and clear-all support.
* **Model Evaluation Page (`/model-performance`):** Interactive 5-model comparison charts, confusion matrix, and top feature importances loaded from `reports/phase5_evaluation_report.json`.
* **JSON REST API:** `/api/predict`, `/api/history`, `/api/stats`, and `/api/health`.

---

## Technology Stack

* **Language:** Python 3.11+ (verified on Python 3.14.5)
* **Machine Learning & Explainability:** Pandas, NumPy, Scikit-learn, XGBoost, SHAP, Joblib
* **URL Processing:** `urllib.parse`, `ipaddress`, `tldextract` (offline bundled PSL snapshot), `re`
* **Backend & WSGI:** Flask, Gunicorn (Linux/cloud), Waitress (Windows)
* **Frontend:** HTML5, CSS3, JavaScript, Bootstrap 5, Chart.js
* **Database & Testing:** SQLite (`sqlite3`), Pytest, Matplotlib, Seaborn, Jupyter

---

## Dataset Source & Anti-Leakage Methodology

* **Primary Dataset:** [PhiUSIIL Phishing URL Dataset — UCI Machine Learning Repository (ID 967)](https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset) (`235,795` raw rows; `1 = Legitimate`, `0 = Phishing`).
  * *Citation:* Prasad, A., & Chandra, S. (2023). *PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning.* Computers & Security.
* **Supplementary Real-World URL Corpora:** Domain-capped (`<= 30`/domain) benign deep URLs from **UNB ISCX-URL-2016** (`6,284` rows) and verified phishing URLs from **PhishTank** (`14,170` rows), eliminating homepage-only bias.
* **Preprocessing & Leakage Prevention (`src/data/preprocess.py`):**
  * Removed `478` duplicate URL strings across the combined corpus (`255,771` unique URLs across `227,866` unique domains).
  * Excluded `28` webpage/HTML-derived columns (unavailable offline without fetching the site).
  * Excluded `3` corpus-dependent reference columns (`URLSimilarityIndex`, `TLDLegitimateProb`, `URLCharProb`) to prevent train-serve skew.
  * Used `StratifiedGroupKFold` grouped by `Domain` (`60%` Train `153,462` / `20%` Val `51,154` / `20%` Test `51,155`) with **zero domain overlap** across splits.

---

## System Architecture

```text
phishguard/
├── data/
│   ├── raw/                     # PhiUSIIL CSV (git-ignored)
│   └── processed/               # Cleaned URLs & 24-feature matrix (git-ignored)
├── models/
│   └── phishguard_pipeline.joblib  # Selected Random Forest pipeline (11.47 MB)
├── notebooks/
│   └── 01_eda_and_preprocessing.ipynb
├── reports/
│   ├── figures/                 # EDA, model comparison, confusion matrix, feature importance PNGs
│   └── phase1..5_*.json         # Reproducible inspection & evaluation metrics
├── src/
│   ├── data/                    # inspect_dataset.py, preprocess.py
│   ├── features/                # url_extractor.py, build_features.py
│   ├── models/                  # train.py, evaluate.py, explainer.py
│   ├── services/                # predictor.py, risk_scorer.py
│   ├── database/                # schema.sql, db.py
│   └── web/                     # app.py, templates/, static/
├── tests/                       # 31 pytest unit, integration, & security tests
├── Dockerfile
├── Procfile
├── wsgi.py
├── requirements.txt
└── .env.example
```

---

## Model Evaluation Results (Unseen-Domain Test Set: `51,155` URLs)

Models are trained on **19 de-biased URL features** (canonicalizing trivial `www.` prefixes and removing homepage-path collection shortcuts) and evaluated treating **Phishing (`label = 0`)** as the positive threat class:

| Model | Accuracy | Phishing Precision | Phishing Recall | Phishing F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Selected)** | **0.9331** | **0.9635** | **0.8843** | **0.9222** | **0.9547** | **0.9529** |
| XGBoost | 0.9328 | 0.9633 | 0.8838 | 0.9218 | 0.9551 | 0.9542 |
| Decision Tree | 0.9323 | 0.9638 | 0.8822 | 0.9212 | 0.9538 | 0.9498 |
| Logistic Regression | 0.8950 | 0.9276 | 0.8306 | 0.8765 | 0.8856 | 0.8971 |
| Support Vector Machine (`LinearSVC` + Calibration) | 0.8845 | 0.9257 | 0.8071 | 0.8624 | 0.8849 | 0.8631 |

### Transparent Risk Score (`0–100`) Formula
$$\text{Risk Score} = \min\bigl(100,\; \text{round}(\text{ML Phishing Score} \times 75 + \min(25, \text{Signal Bonus}))\bigr)$$
* **Low:** `0–24` | **Medium:** `25–49` | **High:** `50–74` | **Critical:** `75–100`

---

## Database Schema (`src/database/schema.sql`)

```sql
CREATE TABLE IF NOT EXISTS scan_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    submitted_url TEXT NOT NULL,
    predicted_label TEXT NOT NULL CHECK (predicted_label IN ('Legitimate', 'Phishing')),
    prediction_probability REAL NOT NULL CHECK (prediction_probability >= 0.0 AND prediction_probability <= 1.0),
    risk_score INTEGER NOT NULL CHECK (risk_score >= 0 AND risk_score <= 100),
    risk_level TEXT NOT NULL CHECK (risk_level IN ('Low', 'Medium', 'High', 'Critical')),
    scan_timestamp TEXT NOT NULL
);
```

---

## Installation & Setup

```cmd
git clone <your-repo-url>
cd phishguard
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Optional)* Copy `.env.example` to `.env` and set a strong `SECRET_KEY`.

---

## Training Pipeline (Reproducing from Raw Data)

```cmd
python src/data/inspect_dataset.py --download
python src/data/preprocess.py
python src/features/build_features.py
python src/models/train.py
python src/models/evaluate.py
```

---

## Running & Deploying the Application

### 1. Local Development
```cmd
python -m src.web.app
```
Open `http://127.0.0.1:5000` in your browser.

### 2. Local Production Server (Windows via Waitress)
```cmd
pip install waitress
waitress-serve --listen=127.0.0.1:5000 wsgi:app
```

### 3. Cloud Deployment (Render / Railway / Docker)
* **Render / Railway:** Connect your GitHub repository; the included [Procfile](Procfile) runs:
  ```text
  web: gunicorn wsgi:app --bind 0.0.0.0:$PORT --workers 2 --timeout 60
  ```
  Set environment variable `SECRET_KEY` in your host's dashboard.
* **Docker:**
  ```cmd
  docker build -t phishguard .
  docker run -p 5000:5000 -e SECRET_KEY=your-secret-key phishguard
  ```

---

## Running Automated Tests

```cmd
python -m pytest -v
```

---

## Evaluation Charts & Visuals

* [Target Distribution](reports/figures/01_label_distribution.png)
* [URL Features by Class](reports/figures/02_url_features_by_label.png)
* [Feature Correlation Heatmap](reports/figures/03_url_feature_correlation.png)
* [5-Model Test Comparison](reports/figures/04_model_comparison.png)
* [Random Forest Confusion Matrix](reports/figures/05_confusion_matrix.png)
* [Feature Importances](reports/figures/06_feature_importance.png)

---

## Known Limitations & Future Improvements

* **Offline URL Scope Only:** v1 does not fetch webpage DOM, SSL certificates, WHOIS domain age, or live DNS records.
* **PhiUSIIL Dataset Bias:** Legitimate URLs in PhiUSIIL are predominantly HTTPS root homepages (`www.domain.tld` with no path), so bare domains without `www.` or legitimate deep links with query strings can receive higher phishing probabilities.
* **Future v2 Roadmap:** Modular email phishing detector (`src/features/email_extractor.py`), optional sandboxed live inspection with strict SSRF controls/timeouts, and broader multi-source training datasets including legitimate deep URLs.
