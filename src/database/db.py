"""Phase 7: SQLite Repository Layer for PhishGuard Scan History.

All queries use parameterized SQL placeholders ('?') to prevent SQL injection
and keep persistence cleanly decoupled from ML prediction code.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Iterator


SCHEMA_PATH = Path(__file__).resolve().with_name("schema.sql")
VALID_LABELS = frozenset({"Legitimate", "Phishing"})
VALID_RISK_LEVELS = frozenset({"Low", "Medium", "High", "Critical"})


def _escape_like(value: str) -> str:
    """Escape SQLite LIKE wildcards so user search terms match literally."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class ScanHistoryRepository:
    """Data-access layer for the SQLite scan_history table."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create the database file and scan_history table if they do not exist."""
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self._connect() as conn:
            conn.executescript(schema_sql)

    def insert_scan(
        self,
        submitted_url: str,
        predicted_label: str,
        prediction_probability: float,
        risk_score: int,
        risk_level: str,
        scan_timestamp: str | None = None,
    ) -> tuple[int, str]:
        """Insert a scan record using parameterized SQL and return (id, timestamp)."""
        if predicted_label not in VALID_LABELS:
            raise ValueError(f"Invalid predicted_label: {predicted_label}")
        if risk_level not in VALID_RISK_LEVELS:
            raise ValueError(f"Invalid risk_level: {risk_level}")

        timestamp = scan_timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        prob_clamped = max(0.0, min(1.0, float(prediction_probability)))
        score_clamped = max(0, min(100, int(risk_score)))

        sql = """
            INSERT INTO scan_history (
                submitted_url,
                predicted_label,
                prediction_probability,
                risk_score,
                risk_level,
                scan_timestamp
            ) VALUES (?, ?, ?, ?, ?, ?)
        """
        with self._connect() as conn:
            cursor = conn.execute(
                sql,
                (
                    submitted_url,
                    predicted_label,
                    round(prob_clamped, 4),
                    score_clamped,
                    risk_level,
                    timestamp,
                ),
            )
            return int(cursor.lastrowid), timestamp

    def get_scan_by_id(self, scan_id: int) -> dict[str, Any] | None:
        """Retrieve a single scan record by primary key."""
        sql = """
            SELECT id, submitted_url, predicted_label, prediction_probability,
                   risk_score, risk_level, scan_timestamp
            FROM scan_history
            WHERE id = ?
        """
        with self._connect() as conn:
            row = conn.execute(sql, (int(scan_id),)).fetchone()
            return dict(row) if row is not None else None

    def list_scans(
        self,
        search: str = "",
        label_filter: str = "",
        risk_filter: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Query scan history with optional search and exact label/risk filters."""
        clauses: list[str] = []
        params: list[Any] = []

        cleaned_search = search.strip()
        if cleaned_search:
            clauses.append("submitted_url LIKE ? ESCAPE '\\'")
            params.append(f"%{_escape_like(cleaned_search)}%")

        cleaned_label = label_filter.strip()
        if cleaned_label in VALID_LABELS:
            clauses.append("predicted_label = ?")
            params.append(cleaned_label)

        cleaned_risk = risk_filter.strip()
        if cleaned_risk in VALID_RISK_LEVELS:
            clauses.append("risk_level = ?")
            params.append(cleaned_risk)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        safe_limit = max(1, min(500, int(limit)))
        safe_offset = max(0, int(offset))

        sql = f"""
            SELECT id, submitted_url, predicted_label, prediction_probability,
                   risk_score, risk_level, scan_timestamp
            FROM scan_history
            {where_sql}
            ORDER BY id DESC
            LIMIT ? OFFSET ?
        """
        params.extend([safe_limit, safe_offset])

        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [dict(row) for row in rows]

    def get_dashboard_stats(self, recent_limit: int = 10) -> dict[str, Any]:
        """Compute aggregate statistics and chart series from scan_history."""
        with self._connect() as conn:
            totals_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_scans,
                    COALESCE(SUM(CASE WHEN predicted_label = 'Phishing' THEN 1 ELSE 0 END), 0) AS phishing_count,
                    COALESCE(SUM(CASE WHEN predicted_label = 'Legitimate' THEN 1 ELSE 0 END), 0) AS legitimate_count,
                    COALESCE(SUM(CASE WHEN risk_level IN ('High', 'Critical') THEN 1 ELSE 0 END), 0) AS high_risk_count
                FROM scan_history
                """
            ).fetchone()

            dist_rows = conn.execute(
                """
                SELECT risk_level, COUNT(*) AS cnt
                FROM scan_history
                GROUP BY risk_level
                """
            ).fetchall()

            activity_rows = conn.execute(
                """
                SELECT
                    substr(scan_timestamp, 1, 10) AS scan_date,
                    COUNT(*) AS total_count,
                    COALESCE(SUM(CASE WHEN predicted_label = 'Phishing' THEN 1 ELSE 0 END), 0) AS phishing_count
                FROM scan_history
                GROUP BY substr(scan_timestamp, 1, 10)
                ORDER BY scan_date DESC
                LIMIT 14
                """
            ).fetchall()

        risk_distribution = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}
        for row in dist_rows:
            if row["risk_level"] in risk_distribution:
                risk_distribution[row["risk_level"]] = int(row["cnt"])

        daily_activity = [
            {
                "date": row["scan_date"],
                "total": int(row["total_count"]),
                "phishing": int(row["phishing_count"]),
            }
            for row in reversed(activity_rows)
        ]

        return {
            "total_scans": int(totals_row["total_scans"]),
            "phishing_count": int(totals_row["phishing_count"]),
            "legitimate_count": int(totals_row["legitimate_count"]),
            "high_risk_count": int(totals_row["high_risk_count"]),
            "risk_distribution": risk_distribution,
            "daily_activity": daily_activity,
            "recent_scans": self.list_scans(limit=recent_limit),
        }

    def delete_scan(self, scan_id: int) -> bool:
        """Delete a single scan record by ID; return True if a row was deleted."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM scan_history WHERE id = ?", (int(scan_id),))
            return cursor.rowcount > 0

    def clear_history(self) -> int:
        """Delete all scan_history records and return the number of rows deleted."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM scan_history")
            return int(cursor.rowcount)
