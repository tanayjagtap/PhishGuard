"""Unit tests for risk scoring, model loading, prediction, and explainability."""

from pathlib import Path

import pytest

from src.services.predictor import InvalidURLError, PhishGuardPredictor
from src.services.risk_scorer import calculate_risk_score, classify_risk_level


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "phishguard_pipeline.joblib"


def test_risk_level_boundaries():
    assert classify_risk_level(0) == "Low"
    assert classify_risk_level(24) == "Low"
    assert classify_risk_level(25) == "Medium"
    assert classify_risk_level(49) == "Medium"
    assert classify_risk_level(50) == "High"
    assert classify_risk_level(74) == "High"
    assert classify_risk_level(75) == "Critical"
    assert classify_risk_level(100) == "Critical"


def test_risk_score_calculation_and_bonus_cap():
    low = calculate_risk_score(0.05, [])
    assert low.risk_score == 4
    assert low.risk_level == "Low"
    assert low.indicator_bonus == 0

    many_indicators = [
        {"code": "has_ip_address"},
        {"code": "has_at_symbol"},
        {"code": "has_punycode"},
        {"code": "has_unusual_port"},
    ]
    capped = calculate_risk_score(1.0, many_indicators)
    assert capped.ml_component == 75.0
    assert capped.indicator_bonus == 25  # Capped at 25
    assert capped.risk_score == 100
    assert capped.risk_level == "Critical"


def test_model_loading_and_predictions():
    assert MODEL_PATH.is_file(), f"Trained model missing at {MODEL_PATH}"
    predictor = PhishGuardPredictor(model_path=MODEL_PATH)

    legit_urls = [
        "https://www.wikipedia.org",
        "https://amazon.in",
        "https://www.amazon.in",
        "https://github.com/tanayjagtap/PhishGuard",
        "https://en.wikipedia.org/wiki/Phishing",
        "https://docs.python.org/3/library/urllib.parse.html",
        "https://www.google.com/search?q=python",
    ]
    for url in legit_urls:
        legit_res = predictor.predict_url(url)
        assert legit_res["prediction"] == "Legitimate", f"Unexpectedly flagged {url}: {legit_res}"
        assert 0 <= legit_res["risk_score"] <= 100
        assert legit_res["risk_level"] in {"Low", "Medium", "High", "Critical"}
        assert 0.0 <= legit_res["model_confidence"] <= 1.0
        assert legit_res["explanation_summary"]
        assert len(legit_res["extracted_features"]) == 24

    suspicious_res = predictor.predict_url("http://192.168.1.10:8080/login?verify=1")
    assert suspicious_res["prediction"] == "Phishing"
    assert suspicious_res["risk_score"] >= 75
    assert suspicious_res["risk_level"] == "Critical"
    indicator_codes = {item["code"] for item in suspicious_res["suspicious_indicators"]}
    assert {"has_ip_address", "has_unusual_port", "has_suspicious_words"}.issubset(indicator_codes)

    cloud_phish = predictor.predict_url(
        "https://firebasestorage.googleapis.com/v0/b/secure-login-update/o/verify.html"
    )
    assert cloud_phish["prediction"] == "Phishing"
    assert cloud_phish["risk_score"] >= 50


def test_predictor_rejects_invalid_url():
    predictor = PhishGuardPredictor(model_path=MODEL_PATH)
    with pytest.raises(InvalidURLError):
        predictor.predict_url("")
    with pytest.raises(InvalidURLError):
        predictor.predict_url("javascript:alert(1)")
