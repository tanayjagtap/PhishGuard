"""Phase 5: Explainable AI (XAI) Module for PhishGuard.

Provides:
1. Human-readable suspicious URL indicators strictly grounded in extracted
   offline features (never inventing unsupported explanations).
2. Local per-URL feature attribution using SHAP TreeExplainer (when compatible
   with the loaded tree-based pipeline) alongside global Random Forest
   feature importances.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.features.url_extractor import FEATURE_DESCRIPTIONS, MODEL_FEATURE_NAMES

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


PHISHING_LABEL = 0


class PhishGuardExplainer:
    """Generates transparent explanations and SHAP attributions for URL predictions."""

    def __init__(self, pipeline: Any, feature_names: list[str] | tuple[str, ...] = MODEL_FEATURE_NAMES):
        self.pipeline = pipeline
        self.feature_names = list(feature_names)
        self.classifier = (
            pipeline.named_steps["classifier"]
            if hasattr(pipeline, "named_steps") and "classifier" in pipeline.named_steps
            else pipeline
        )
        self.classes = list(getattr(self.pipeline, "classes_", [0, 1]))
        self.phishing_class_idx = (
            self.classes.index(PHISHING_LABEL) if PHISHING_LABEL in self.classes else 0
        )

        # Global feature importances for tree-based classifiers
        if hasattr(self.classifier, "feature_importances_"):
            raw_imp = np.asarray(self.classifier.feature_importances_, dtype=float)
            self.global_importances = {
                name: round(float(val), 6) for name, val in zip(self.feature_names, raw_imp)
            }
        else:
            self.global_importances = {name: 0.0 for name in self.feature_names}

        # Initialize SHAP TreeExplainer if classifier is tree-based
        self.tree_explainer = None
        self.shap_enabled = False
        is_tree = hasattr(self.classifier, "estimators_") or (
            self.classifier.__class__.__name__ in {"DecisionTreeClassifier", "XGBClassifier"}
        )
        if SHAP_AVAILABLE and is_tree:
            try:
                self.tree_explainer = shap.TreeExplainer(self.classifier)
                self.shap_enabled = True
            except Exception:
                self.tree_explainer = None
                self.shap_enabled = False

    def compute_local_shap(self, feature_df: pd.DataFrame) -> dict[str, float] | None:
        """Return per-feature SHAP values pushing toward Phishing (positive = more phishing risk)."""
        if not self.shap_enabled or self.tree_explainer is None:
            return None

        try:
            try:
                shap_values = self.tree_explainer.shap_values(feature_df, check_additivity=False)
            except TypeError:
                shap_values = self.tree_explainer.shap_values(feature_df)
            if isinstance(shap_values, list):
                arr = np.asarray(shap_values[self.phishing_class_idx], dtype=float)[0]
            else:
                arr_all = np.asarray(shap_values, dtype=float)
                if arr_all.ndim == 3:
                    arr = arr_all[0, :, self.phishing_class_idx]
                elif arr_all.ndim == 2:
                    raw_row = arr_all[0]
                    arr = -raw_row if self.classifier.__class__.__name__ == "XGBClassifier" else raw_row
                else:
                    return None

            return {
                name: round(float(val), 5)
                for name, val in zip(self.feature_names, arr)
            }
        except Exception:
            return None

    @staticmethod
    def detect_suspicious_indicators(features: dict[str, float | int]) -> list[dict[str, str]]:
        """Identify human-readable suspicious URL traits directly from extracted features."""
        indicators: list[dict[str, str]] = []

        if int(features.get("has_ip_address", 0)) == 1:
            indicators.append(
                {
                    "code": "has_ip_address",
                    "severity": "high",
                    "title": "IP address used instead of a domain",
                    "detail": "Legitimate services rarely ask users to log in via a raw IP address.",
                }
            )
        if int(features.get("has_at_symbol", 0)) == 1:
            indicators.append(
                {
                    "code": "has_at_symbol",
                    "severity": "high",
                    "title": "Contains '@' symbol in URL",
                    "detail": "The '@' symbol can mislead users by hiding the actual destination host after '@'.",
                }
            )
        if int(features.get("has_punycode", 0)) == 1:
            indicators.append(
                {
                    "code": "has_punycode",
                    "severity": "high",
                    "title": "Punycode ('xn--') domain encoding detected",
                    "detail": "Internationalized domain encoding is sometimes abused in homograph lookalike attacks.",
                }
            )
        if int(features.get("has_suspicious_encoding", 0)) == 1:
            indicators.append(
                {
                    "code": "has_suspicious_encoding",
                    "severity": "medium",
                    "title": "Suspicious percent-encoding detected",
                    "detail": "Encoded control/special characters in the URL may be used to obscure the real target.",
                }
            )
        if int(features.get("has_unusual_port", 0)) == 1:
            indicators.append(
                {
                    "code": "has_unusual_port",
                    "severity": "medium",
                    "title": "Non-standard network port specified",
                    "detail": "Standard web traffic uses ports 80 or 443; unusual ports warrant caution.",
                }
            )
        if int(features.get("is_url_shortener", 0)) == 1:
            indicators.append(
                {
                    "code": "is_url_shortener",
                    "severity": "medium",
                    "title": "Known URL shortener domain",
                    "detail": "Shortened links hide the true destination domain until clicked.",
                }
            )
        if int(features.get("has_suspicious_words", 0)) == 1:
            count = int(features.get("suspicious_word_count", 1))
            indicators.append(
                {
                    "code": "has_suspicious_words",
                    "severity": "medium",
                    "title": f"Suspicious keywords in URL ({count} matched)",
                    "detail": "Contains terms commonly used in credential-harvesting lures (e.g., login, verify, secure).",
                }
            )
        url_len = int(features.get("url_length", 0))
        if url_len > 75:
            indicators.append(
                {
                    "code": "url_length",
                    "severity": "medium",
                    "title": f"Unusually long URL ({url_len} characters)",
                    "detail": "Long URLs are often used to bury deceptive subdomains or redirect parameters.",
                }
            )
        subdomains = int(features.get("num_subdomains", 0))
        if subdomains >= 3:
            indicators.append(
                {
                    "code": "num_subdomains",
                    "severity": "medium",
                    "title": f"Suspicious number of subdomains ({subdomains})",
                    "detail": "Multiple chained subdomains can imitate trusted brand names before the real domain.",
                }
            )
        digit_ratio = float(features.get("digit_ratio", 0.0))
        domain_digit_ratio = float(features.get("domain_digit_ratio", 0.0))
        if digit_ratio >= 0.15 or domain_digit_ratio >= 0.25:
            indicators.append(
                {
                    "code": "digit_ratio",
                    "severity": "low",
                    "title": "Elevated numeric digit ratio in URL or domain",
                    "detail": f"URL digit ratio is {digit_ratio:.1%} (domain digit ratio {domain_digit_ratio:.1%}).",
                }
            )
        special_ratio = float(features.get("special_char_ratio", 0.0))
        special_count = int(features.get("num_special_chars", 0))
        hyphens = int(features.get("num_hyphens", 0))
        if (special_count >= 8 and special_ratio >= 0.28) or hyphens >= 3:
            indicators.append(
                {
                    "code": "special_char_ratio",
                    "severity": "low",
                    "title": "Unusual URL punctuation or hyphenation",
                    "detail": f"Contains {hyphens} hyphen(s) and {special_ratio:.1%} non-alphanumeric characters.",
                }
            )
        if int(features.get("is_https", 0)) == 0:
            indicators.append(
                {
                    "code": "is_https",
                    "severity": "low",
                    "title": "Unencrypted HTTP scheme (no HTTPS)",
                    "detail": "HTTPS alone does not guarantee safety, but plain HTTP lacks transport encryption.",
                }
            )

        return indicators

    def explain_prediction(
        self,
        features: dict[str, float | int],
        predicted_label: str,
        phishing_probability: float,
    ) -> dict[str, Any]:
        """Produce full structured explanation for a single URL prediction."""
        feature_df = pd.DataFrame(
            [[features[name] for name in self.feature_names]],
            columns=self.feature_names,
        )
        local_shap = self.compute_local_shap(feature_df)
        indicators = self.detect_suspicious_indicators(features)

        contributors = []
        for name in self.feature_names:
            val = features[name]
            imp = self.global_importances.get(name, 0.0)
            shap_val = local_shap.get(name) if local_shap is not None else None
            contributors.append(
                {
                    "feature": name,
                    "value": val,
                    "global_importance": imp,
                    "shap_phishing_impact": shap_val,
                    "description": FEATURE_DESCRIPTIONS.get(name, ""),
                }
            )

        if local_shap is not None:
            contributors.sort(key=lambda c: abs(c["shap_phishing_impact"] or 0.0), reverse=True)
        else:
            contributors.sort(key=lambda c: c["global_importance"], reverse=True)

        top_contributors = contributors[:6]

        if predicted_label == "Phishing":
            if indicators:
                top_titles = "; ".join(item["title"] for item in indicators[:3])
                summary = (
                    f"Model estimates a {phishing_probability:.1%} phishing likelihood based on URL structure. "
                    f"Key signals detected: {top_titles}."
                )
            else:
                top_feat_names = ", ".join(c["feature"] for c in top_contributors[:3])
                summary = (
                    f"Model estimates a {phishing_probability:.1%} phishing likelihood driven primarily by "
                    f"URL structural features ({top_feat_names})."
                )
        else:
            if indicators:
                top_titles = "; ".join(item["title"] for item in indicators[:2])
                summary = (
                    f"Model predicts Legitimate ({1.0 - phishing_probability:.1%} class likelihood), "
                    f"though minor caution flags were noted: {top_titles}."
                )
            else:
                summary = (
                    f"Model predicts Legitimate ({1.0 - phishing_probability:.1%} class likelihood) "
                    "with no major suspicious URL indicators detected offline."
                )

        return {
            "summary": summary,
            "suspicious_indicators": indicators,
            "top_contributors": top_contributors,
            "shap_used": local_shap is not None,
        }
