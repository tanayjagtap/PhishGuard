"""Phase 6: Transparent Risk Scoring Engine for PhishGuard.

Calculates a 0-100 Risk Score and categorical Risk Level (Low, Medium, High, Critical)
by combining:
1. ML Model Component (0-75 points): phishing probability * 75.
   Note: A random-forest class probability is an uncalibrated model confidence
   score on the training distribution, NOT a calibrated real-world probability.
2. Heuristic Indicator Bonus (0-25 points, capped): explicit offline URL signal
   weights so rare high-risk patterns (e.g., raw IP, '@', Punycode) remain
   transparently reflected even when rare in the training corpus.
"""

from __future__ import annotations

from dataclasses import dataclass


INDICATOR_WEIGHTS: dict[str, int] = {
    "has_ip_address": 15,
    "has_at_symbol": 12,
    "has_punycode": 12,
    "has_suspicious_encoding": 8,
    "has_unusual_port": 8,
    "is_url_shortener": 8,
    "has_suspicious_words": 5,
    "url_length": 4,
    "num_subdomains": 4,
    "digit_ratio": 3,
    "special_char_ratio": 3,
    "is_https": 3,
}


@dataclass(frozen=True)
class RiskAssessment:
    """Structured transparent risk score output."""

    risk_score: int
    risk_level: str
    ml_component: float
    indicator_bonus: int
    formula_explanation: str


def classify_risk_level(score: int) -> str:
    """Map numeric risk score (0-100) to Low, Medium, High, or Critical."""
    if score >= 75:
        return "Critical"
    if score >= 50:
        return "High"
    if score >= 25:
        return "Medium"
    return "Low"


def calculate_risk_score(
    phishing_probability: float,
    suspicious_indicators: list[dict[str, str]],
) -> RiskAssessment:
    """Calculate transparent 0-100 risk score from ML probability and indicators."""
    clipped_prob = max(0.0, min(1.0, float(phishing_probability)))
    ml_component = round(clipped_prob * 75.0, 2)

    raw_bonus = sum(
        INDICATOR_WEIGHTS.get(item.get("code", ""), 0)
        for item in suspicious_indicators
    )
    indicator_bonus = min(25, raw_bonus)

    total_score = int(min(100, max(0, round(ml_component + indicator_bonus))))
    risk_level = classify_risk_level(total_score)

    formula_explanation = (
        f"Risk Score ({total_score}/100) = ML Component ({ml_component:.1f}/75 from model "
        f"phishing score {clipped_prob:.1%}) + URL Signal Bonus ({indicator_bonus}/25, capped). "
        "Note: Model probability is an uncalibrated ML score, not a guaranteed measure of safety."
    )

    return RiskAssessment(
        risk_score=total_score,
        risk_level=risk_level,
        ml_component=ml_component,
        indicator_bonus=indicator_bonus,
        formula_explanation=formula_explanation,
    )
