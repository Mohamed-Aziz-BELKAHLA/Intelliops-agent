"""Basic smoke tests for the IntelliOps FastAPI endpoints.

All tests mock external dependencies (PostgreSQL, LLM, ML models) so they
run in CI without any real services.
"""
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _make_db_mock(*result_sets):
    """Build a mock SQLAlchemy engine returning preset rows per execute() call.

    Pass one list-of-dicts per expected conn.execute() call in call order.
    fetchall() returns the full list; first() returns the first element.
    """
    results = []
    for rows in result_sets:
        r = MagicMock()
        r.mappings.return_value.fetchall.return_value = list(rows)
        r.mappings.return_value.first.return_value = rows[0] if rows else None
        results.append(r)

    mock_conn = MagicMock()
    if len(results) == 1:
        mock_conn.execute.return_value = results[0]
    else:
        mock_conn.execute.side_effect = results

    mock_engine = MagicMock()
    mock_engine.connect.return_value.__enter__.return_value = mock_conn
    return mock_engine


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

def test_health_returns_ok():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# GET /engines
# ---------------------------------------------------------------------------

def test_get_engines_returns_200_and_list():
    rows = [
        {"engine_id": 1, "dataset": "FD001", "latest_cycle": 200, "rul": 50},
        {"engine_id": 2, "dataset": "FD001", "latest_cycle": 180, "rul": 20},
    ]
    with patch("api.routes.engines._get_db", return_value=_make_db_mock(rows)):
        response = client.get("/engines")

    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 2
    assert data[0]["engine_id"] == 1
    assert data[0]["status"] == "WARNING"   # rul=50 → WARNING
    assert data[1]["status"] == "CRITICAL"  # rul=20 → CRITICAL


# ---------------------------------------------------------------------------
# GET /fleet/summary
# ---------------------------------------------------------------------------

def test_fleet_summary_returns_200():
    dataset_rows = [
        {
            "dataset": "FD001",
            "engines": 100,
            "total_readings": 20_000,
            "anomaly_count": 500,
            "avg_rul": 85.5,
            "anomaly_pct": 2.5,
        }
    ]
    risk_rows = [
        {"risk_level": "NORMAL",   "engine_count": 80},
        {"risk_level": "WARNING",  "engine_count": 15},
        {"risk_level": "CRITICAL", "engine_count": 5},
    ]
    avg_rul_row = [{"avg_rul": 85.5}]

    db = _make_db_mock(dataset_rows, risk_rows, avg_rul_row)
    with patch("api.routes.fleet._get_db", return_value=db):
        response = client.get("/fleet/summary")

    assert response.status_code == 200
    data = response.json()
    assert "total_engines" in data
    assert data["total_engines"] == 100
    assert data["critical"] == 5
    assert data["warning"] == 15
    assert data["normal"] == 80
    assert data["avg_rul"] == pytest.approx(85.5)
    assert len(data["datasets"]) == 1
    assert data["datasets"][0]["dataset"] == "FD001"


# ---------------------------------------------------------------------------
# POST /agent/chat
# ---------------------------------------------------------------------------

def test_agent_chat_returns_response_field():
    with patch("api.routes.agent.run_agent", return_value="All 100 engines are healthy."):
        response = client.post("/agent/chat", json={"query": "Fleet status?"})

    assert response.status_code == 200
    data = response.json()
    assert "response" in data
    assert data["response"] == "All 100 engines are healthy."


def test_agent_chat_empty_query_returns_422():
    response = client.post("/agent/chat", json={"query": "   "})
    assert response.status_code == 422
