"""Phase 6, 7 & 8: Flask Application Factory, API, and Web Dashboard Routes.

Security Controls:
- Untrusted URLs are validated strictly offline (never fetched or opened).
- Secrets and paths come from environment variables (.env) with safe fallbacks.
- Internal file paths and stack traces are never returned to clients.
- Jinja2 autoescaping protects rendered HTML against XSS from malicious URLs.
- All SQLite operations use parameterized queries via ScanHistoryRepository.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, redirect, render_template, request, url_for

from src.database.db import ScanHistoryRepository
from src.services.predictor import InvalidURLError, PhishGuardPredictor


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_path(env_val: str | None, default_rel: str) -> Path:
    if not env_val:
        return PROJECT_ROOT / default_rel
    candidate = Path(env_val)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _load_evaluation_report(report_path: Path) -> dict | None:
    if not report_path.is_file():
        return None
    try:
        return json.loads(report_path.read_text(encoding="utf-8"))
    except Exception:
        return None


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
    app.config["DATABASE_PATH"] = _resolve_path(
        os.environ.get("DATABASE_PATH"), "instance/phishguard.db"
    )
    app.config["EVAL_REPORT_PATH"] = _resolve_path(
        os.environ.get("EVAL_REPORT_PATH"), "reports/phase5_evaluation_report.json"
    )
    app.config["MAX_URL_LENGTH"] = int(os.environ.get("MAX_URL_LENGTH", "2048"))
    app.config["TESTING"] = False

    if test_config:
        app.config.update(test_config)

    db_repo = ScanHistoryRepository(app.config["DATABASE_PATH"])
    db_repo.init_db()
    app.extensions["db_repo"] = db_repo

    predictor = PhishGuardPredictor(
        model_path=app.config["MODEL_PATH"],
        max_url_length=int(app.config["MAX_URL_LENGTH"]),
    )
    app.extensions["predictor"] = predictor

    def _run_and_record_scan(raw_url: object) -> dict:
        result = predictor.predict_url(raw_url)
        scan_id, scan_timestamp = db_repo.insert_scan(
            submitted_url=result["normalized_url"],
            predicted_label=result["prediction"],
            prediction_probability=result["model_confidence"],
            risk_score=result["risk_score"],
            risk_level=result["risk_level"],
        )
        result["scan_id"] = scan_id
        result["scan_timestamp"] = scan_timestamp
        return result

    @app.get("/")
    def index():
        return render_template("index.html", error=None, submitted_url="", active_page="home")

    @app.post("/scan")
    def scan_url_form():
        submitted_url = request.form.get("url", "")
        try:
            result = _run_and_record_scan(submitted_url)
            return render_template("results.html", result=result, active_page="home")
        except InvalidURLError as exc:
            return (
                render_template(
                    "index.html",
                    error=str(exc),
                    submitted_url=submitted_url,
                    active_page="home",
                ),
                400,
            )

    @app.get("/dashboard")
    def dashboard():
        stats = db_repo.get_dashboard_stats(recent_limit=10)
        return render_template("dashboard.html", stats=stats, active_page="dashboard")

    @app.get("/history")
    def history():
        search = request.args.get("q", "")
        label_filter = request.args.get("label", "")
        risk_filter = request.args.get("risk_level", "")
        scans = db_repo.list_scans(
            search=search,
            label_filter=label_filter,
            risk_filter=risk_filter,
            limit=200,
        )
        return render_template(
            "history.html",
            scans=scans,
            search=search,
            label_filter=label_filter,
            risk_filter=risk_filter,
            active_page="history",
        )

    @app.post("/history/delete/<int:scan_id>")
    def delete_history_item(scan_id: int):
        db_repo.delete_scan(scan_id)
        return redirect(url_for("history"))

    @app.post("/history/clear")
    def clear_history_form():
        db_repo.clear_history()
        return redirect(url_for("history"))

    @app.get("/model-performance")
    def model_performance():
        report = _load_evaluation_report(Path(app.config["EVAL_REPORT_PATH"]))
        return render_template(
            "model_performance.html",
            report=report,
            active_page="performance",
        )

    @app.get("/about")
    def about():
        return render_template("about.html", active_page="about")

    @app.post("/api/predict")
    def api_predict():
        if not request.is_json:
            return jsonify({"error": "Request body must be valid JSON."}), 400

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or "url" not in payload:
            return jsonify({"error": "JSON payload must contain a 'url' field."}), 400

        try:
            result = _run_and_record_scan(payload.get("url"))
            return jsonify(result), 200
        except InvalidURLError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/api/history")
    def api_history():
        search = request.args.get("q", "")
        label_filter = request.args.get("label", "")
        risk_filter = request.args.get("risk_level", "")
        limit = request.args.get("limit", "100")
        try:
            limit_int = int(limit)
        except ValueError:
            limit_int = 100
        scans = db_repo.list_scans(
            search=search,
            label_filter=label_filter,
            risk_filter=risk_filter,
            limit=limit_int,
        )
        return jsonify({"count": len(scans), "scans": scans}), 200

    @app.get("/api/stats")
    def api_stats():
        return jsonify(db_repo.get_dashboard_stats()), 200

    @app.delete("/api/history/<int:scan_id>")
    def api_delete_scan(scan_id: int):
        deleted = db_repo.delete_scan(scan_id)
        if not deleted:
            return jsonify({"error": "Scan record not found."}), 404
        return jsonify({"deleted": True, "id": scan_id}), 200

    @app.delete("/api/history")
    def api_clear_history():
        deleted_count = db_repo.clear_history()
        return jsonify({"deleted_count": deleted_count}), 200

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
        return (
            render_template(
                "index.html",
                error="Requested page not found.",
                submitted_url="",
                active_page="home",
            ),
            404,
        )

    @app.errorhandler(500)
    def handle_server_error(_err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "An internal server error occurred."}), 500
        return (
            render_template(
                "index.html",
                error="An unexpected error occurred while analyzing the URL.",
                submitted_url="",
                active_page="home",
            ),
            500,
        )

    return app


if __name__ == "__main__":
    flask_app = create_app()
    debug_mode = os.environ.get("FLASK_ENV", "production") == "development"
    flask_app.run(host="127.0.0.1", port=5000, debug=debug_mode)
