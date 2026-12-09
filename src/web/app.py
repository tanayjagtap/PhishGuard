"""Phase 6: Flask Application Factory and Prediction Routes for PhishGuard.

Security Controls:
- Untrusted URLs are validated strictly offline (never fetched or opened).
- Secrets and paths come from environment variables (.env) with safe fallbacks.
- Internal file paths and stack traces are never returned to clients.
- Jinja2 autoescaping protects rendered HTML against XSS from malicious URLs.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

from src.services.predictor import InvalidURLError, PhishGuardPredictor


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_path(env_val: str | None, default_rel: str) -> Path:
    if not env_val:
        return PROJECT_ROOT / default_rel
    candidate = Path(env_val)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def create_app(test_config: dict | None = None) -> Flask:
    """Create and configure the PhishGuard Flask application."""
    load_dotenv(PROJECT_ROOT / ".env")

    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )

    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY") or os.urandom(24).hex()
    app.config["MODEL_PATH"] = _resolve_path(
        os.environ.get("MODEL_PATH"), "models/phishguard_pipeline.joblib"
    )
    app.config["MAX_URL_LENGTH"] = int(os.environ.get("MAX_URL_LENGTH", "2048"))
    app.config["TESTING"] = False

    if test_config:
        app.config.update(test_config)

    predictor = PhishGuardPredictor(
        model_path=app.config["MODEL_PATH"],
        max_url_length=int(app.config["MAX_URL_LENGTH"]),
    )
    app.extensions["predictor"] = predictor

    @app.get("/")
    def index():
        return render_template("index.html", error=None, submitted_url="")

    @app.post("/scan")
    def scan_url_form():
        submitted_url = request.form.get("url", "")
        try:
            result = predictor.predict_url(submitted_url)
            return render_template("results.html", result=result)
        except InvalidURLError as exc:
            return (
                render_template("index.html", error=str(exc), submitted_url=submitted_url),
                400,
            )

    @app.post("/api/predict")
    def api_predict():
        if not request.is_json:
            return jsonify({"error": "Request body must be valid JSON."}), 400

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or "url" not in payload:
            return jsonify({"error": "JSON payload must contain a 'url' field."}), 400

        try:
            result = predictor.predict_url(payload.get("url"))
            return jsonify(result), 200
        except InvalidURLError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/api/health")
    def api_health():
        return (
            jsonify(
                {
                    "status": "ok",
                    "model_loaded": True,
                    "model_name": predictor.model_name,
                    "shap_enabled": predictor.explainer.shap_enabled,
                }
            ),
            200,
        )

    @app.errorhandler(404)
    def handle_not_found(_err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Endpoint not found."}), 404
        return render_template("index.html", error="Requested page not found.", submitted_url=""), 404

    @app.errorhandler(500)
    def handle_server_error(_err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "An internal server error occurred."}), 500
        return (
            render_template(
                "index.html",
                error="An unexpected error occurred while analyzing the URL.",
                submitted_url="",
            ),
            500,
        )

    return app


if __name__ == "__main__":
    flask_app = create_app()
    debug_mode = os.environ.get("FLASK_ENV", "production") == "development"
    flask_app.run(host="127.0.0.1", port=5000, debug=debug_mode)
