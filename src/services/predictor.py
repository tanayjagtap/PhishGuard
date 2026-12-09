"""Phase 6: Prediction Service Orchestrator for PhishGuard.

Loads the persisted Joblib pipeline once and executes the full offline
inference workflow:
1. Validate and normalize the submitted URL.
2. Extract deterministic 24-feature vector.
3. Predict Phishing vs. Legitimate and class probabilities.
4. Generate SHAP/feature-grounded explanations.
5. Compute transparent 0-100 risk score and risk level.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.features.url_extractor import (
    FEATURE_NAMES,
    MAX_URL_LENGTH_DEFAULT,
    MODEL_FEATURE_NAMES,
    extract_url_features,
    validate_and_normalize_url,
)
from src.models.explainer import PhishGuardExplainer
from src.services.risk_scorer import calculate_risk_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "phishguard_pipeline.joblib"
PHISHING_LABEL = 0
LEGITIMATE_LABEL = 1


class InvalidURLError(ValueError):
    """Raised when user-submitted URL input fails security or format validation."""


class PhishGuardPredictor:
    """Thread-safe inference wrapper around the trained PhishGuard ML pipeline."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        max_url_length: int = MAX_URL_LENGTH_DEFAULT,
    ):
        self.model_path = Path(model_path)
        self.max_url_length = max_url_length
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Trained model artifact not found at {self.model_path}. "
                "Run 'python src/models/train.py' first."
            )

        artifact = joblib.load(self.model_path)
        self.pipeline = artifact["pipeline"]
        self.model_name: str = artifact.get("model_name", "Unknown Model")
        self.feature_names: list[str] = list(artifact.get("feature_names", MODEL_FEATURE_NAMES))

        classes = list(self.pipeline.classes_)
        self.phishing_idx = classes.index(PHISHING_LABEL)
        self.legitimate_idx = classes.index(LEGITIMATE_LABEL)

        self.explainer = PhishGuardExplainer(self.pipeline, self.feature_names)

    def predict_url(self, raw_url: object) -> dict[str, Any]:
        """Validate, extract features, predict, explain, and score a submitted URL."""
        validation = validate_and_normalize_url(raw_url, max_length=self.max_url_length)
        if not validation.is_valid:
            raise InvalidURLError(validation.error_message or "Invalid URL input.")

        normalized_url = validation.normalized_url
        features = extract_url_features(normalized_url, validate=False)
        feature_df = pd.DataFrame(
            [[features[name] for name in self.feature_names]],
            columns=self.feature_names,
        )

        raw_pred = int(self.pipeline.predict(feature_df)[0])
        probs = self.pipeline.predict_proba(feature_df)[0]
        phishing_prob = float(probs[self.phishing_idx])
        legitimate_prob = float(probs[self.legitimate_idx])

        predicted_label = "Phishing" if raw_pred == PHISHING_LABEL else "Legitimate"
        model_confidence = phishing_prob if predicted_label == "Phishing" else legitimate_prob

        explanation = self.explainer.explain_prediction(
            features=features,
            predicted_label=predicted_label,
            phishing_probability=phishing_prob,
        )
        risk = calculate_risk_score(
            phishing_probability=phishing_prob,
            suspicious_indicators=explanation["suspicious_indicators"],
        )

        return {
            "submitted_url": str(raw_url).strip(),
            "normalized_url": normalized_url,
            "prediction": predicted_label,
            "phishing_probability": round(phishing_prob, 4),
            "legitimate_probability": round(legitimate_prob, 4),
            "model_confidence": round(model_confidence, 4),
            "model_confidence_pct": round(model_confidence * 100.0, 2),
            "risk_score": risk.risk_score,
            "risk_level": risk.risk_level,
            "risk_breakdown": {
                "ml_component": risk.ml_component,
                "indicator_bonus": risk.indicator_bonus,
                "formula_explanation": risk.formula_explanation,
            },
            "suspicious_indicators": explanation["suspicious_indicators"],
            "explanation_summary": explanation["summary"],
            "top_contributors": explanation["top_contributors"],
            "shap_used": explanation["shap_used"],
            "extracted_features": {name: features[name] for name in FEATURE_NAMES},
            "model_name": self.model_name,
        }
