"""Unit tests for the SQLite ScanHistoryRepository."""

import pytest

from src.database.db import ScanHistoryRepository


@pytest.fixture()
def repo(tmp_path):
    db_file = tmp_path / "test_phishguard.db"
    repository = ScanHistoryRepository(db_file)
    repository.init_db()
    return repository


def test_insert_and_retrieve_scan(repo):
    scan_id, ts = repo.insert_scan(
        submitted_url="https://www.wikipedia.org",
        predicted_label="Legitimate",
        prediction_probability=0.96,
        risk_score=3,
        risk_level="Low",
    )
    assert scan_id == 1
    assert "UTC" in ts

    row = repo.get_scan_by_id(scan_id)
    assert row is not None
    assert row["submitted_url"] == "https://www.wikipedia.org"
    assert row["predicted_label"] == "Legitimate"
    assert row["risk_score"] == 3
    assert row["risk_level"] == "Low"


def test_search_filter_and_sql_injection_safety(repo):
    repo.insert_scan("https://www.google.com", "Legitimate", 0.95, 3, "Low")
    repo.insert_scan("http://192.168.1.10:8080/login", "Phishing", 1.0, 100, "Critical")
    repo.insert_scan("https://example.com/100%_safe", "Phishing", 0.85, 65, "High")

    assert len(repo.list_scans()) == 3
    assert len(repo.list_scans(label_filter="Phishing")) == 2
    assert len(repo.list_scans(risk_filter="Critical")) == 1

    # Escaped LIKE wildcard '%' matches literally instead of matching all rows
    percent_matches = repo.list_scans(search="100%")
    assert len(percent_matches) == 1
    assert percent_matches[0]["submitted_url"] == "https://example.com/100%_safe"

    # SQL injection payload returns 0 matches and leaves table intact
    sqli_matches = repo.list_scans(search="' OR '1'='1'; DROP TABLE scan_history; --")
    assert sqli_matches == []
    assert len(repo.list_scans()) == 3


def test_dashboard_stats_and_delete(repo):
    id1, _ = repo.insert_scan("https://www.google.com", "Legitimate", 0.95, 3, "Low")
    repo.insert_scan("http://192.168.1.10:8080/login", "Phishing", 1.0, 100, "Critical")

    stats = repo.get_dashboard_stats()
    assert stats["total_scans"] == 2
    assert stats["phishing_count"] == 1
    assert stats["legitimate_count"] == 1
    assert stats["high_risk_count"] == 1
    assert stats["risk_distribution"]["Low"] == 1
    assert stats["risk_distribution"]["Critical"] == 1

    assert repo.delete_scan(id1) is True
    assert repo.delete_scan(id1) is False
    assert len(repo.list_scans()) == 1

    cleared = repo.clear_history()
    assert cleared == 1
    assert repo.list_scans() == []


def test_invalid_constraints_rejected(repo):
    with pytest.raises(ValueError):
        repo.insert_scan("https://example.com", "Unknown", 0.5, 50, "Medium")
    with pytest.raises(ValueError):
        repo.insert_scan("https://example.com", "Phishing", 0.9, 90, "Extreme")
