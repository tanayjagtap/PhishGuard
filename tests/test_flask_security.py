"""Integration and security tests for the Flask web application and API."""

import pytest

from src.web.app import create_app


@pytest.fixture()
def client(tmp_path):
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": tmp_path / "flask_test.db",
        }
    )
    return app.test_client()


def test_all_pages_render_and_api_health(client):
    assert client.get("/").status_code == 200
    assert client.get("/dashboard").status_code == 200
    assert client.get("/history").status_code == 200
    assert client.get("/about").status_code == 200
    assert client.get("/model-performance").status_code == 404

    about_html = client.get("/about").data
    assert b"Technology Stack" not in about_html
    assert b"Model Performance" not in client.get("/").data

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"


def test_api_predict_and_history_lifecycle(client):
    res = client.post("/api/predict", json={"url": "http://192.168.1.10:8080/login?verify=1"})
    assert res.status_code == 200
    body = res.get_json()
    assert body["prediction"] == "Phishing"
    assert body["risk_level"] == "Critical"
    scan_id = body["scan_id"]

    hist = client.get("/api/history").get_json()
    assert hist["count"] == 1

    stats = client.get("/api/stats").get_json()
    assert stats["total_scans"] == 1
    assert stats["phishing_count"] == 1

    del_res = client.delete(f"/api/history/{scan_id}")
    assert del_res.status_code == 200
    assert client.get("/api/history").get_json()["count"] == 0


def test_invalid_inputs_and_no_stack_trace_leakage(client):
    for bad in ("", "   ", "javascript:alert(1)", "http://[::1"):
        r_api = client.post("/api/predict", json={"url": bad})
        assert r_api.status_code == 400
        payload = r_api.get_json()
        assert "error" in payload
        assert "Traceback" not in str(payload)
        assert "C:\\" not in str(payload)

        r_form = client.post("/scan", data={"url": bad})
        assert r_form.status_code == 400
        assert b"Traceback" not in r_form.data


def test_xss_escaping_in_scan_and_history(client):
    xss_url = "https://example.com/?q=<script>alert(1)</script>"
    r_scan = client.post("/scan", data={"url": xss_url})
    assert r_scan.status_code == 200
    assert b"<script>alert(1)</script>" not in r_scan.data
    assert b"&lt;script&gt;alert(1)&lt;/script&gt;" in r_scan.data

    r_hist = client.get("/history")
    assert r_hist.status_code == 200
    assert b"<script>alert(1)</script>" not in r_hist.data
    assert b"&lt;script&gt;alert(1)&lt;/script&gt;" in r_hist.data
