-- PhishGuard SQLite Database Schema
-- Stores offline URL scan predictions and risk assessments.

CREATE TABLE IF NOT EXISTS scan_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    submitted_url TEXT NOT NULL,
    predicted_label TEXT NOT NULL CHECK (predicted_label IN ('Legitimate', 'Phishing')),
    prediction_probability REAL NOT NULL CHECK (prediction_probability >= 0.0 AND prediction_probability <= 1.0),
    risk_score INTEGER NOT NULL CHECK (risk_score >= 0 AND risk_score <= 100),
    risk_level TEXT NOT NULL CHECK (risk_level IN ('Low', 'Medium', 'High', 'Critical')),
    scan_timestamp TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_scan_history_timestamp
    ON scan_history (scan_timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_scan_history_label
    ON scan_history (predicted_label);

CREATE INDEX IF NOT EXISTS idx_scan_history_risk_level
    ON scan_history (risk_level);
