"""
mcp/server.py
-------------
Standalone MCP server (stdio transport) exposing three IntelliOps tools.

Tools
-----
get_engine_status(engine_id)   — latest RUL prediction + anomaly score
get_fleet_summary()            — fleet-wide KPIs from PostgreSQL
search_maintenance_docs(query) — semantic search over knowledge-base docs

Run directly:
    python mcp/server.py

Or via Claude Desktop / any MCP client — see mcp/config.json.
"""

import sys
from functools import lru_cache
from pathlib import Path

# Ensure project root is on sys.path so local packages (db, agents, graph) resolve.
# This is needed when the server is spawned as a subprocess by an MCP client.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(_PROJECT_ROOT / ".env")

import joblib
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("IntelliOps")

# ---------------------------------------------------------------------------
# Shared helpers (self-contained — no private imports from agents.tools)
# ---------------------------------------------------------------------------

PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"

ACTIVE_SENSORS = [
    "sensor_2",  "sensor_3",  "sensor_4",  "sensor_5",  "sensor_6",
    "sensor_7",  "sensor_8",  "sensor_9",  "sensor_11", "sensor_12",
    "sensor_13", "sensor_14", "sensor_15", "sensor_16", "sensor_17",
    "sensor_20", "sensor_21",
]


@lru_cache(maxsize=4)
def _model(filename: str):
    """Load and cache a joblib model from data/processed/."""
    path = PROCESSED_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Model '{filename}' not found in {PROCESSED_DIR}. "
            "Run notebook 02_ml_models.ipynb first."
        )
    return joblib.load(path)


def _risk(rul: float) -> str:
    if rul < 30:
        return "CRITICAL"
    if rul < 60:
        return "WARNING"
    return "NORMAL"


# ---------------------------------------------------------------------------
# Tool 1 — Engine status: RUL + anomaly score
# ---------------------------------------------------------------------------

@mcp.tool()
def get_engine_status(engine_id: int) -> dict:
    """Return current RUL prediction and anomaly score for a specific engine.

    Fetches the last 5 sensor-reading cycles from PostgreSQL, runs the
    Random Forest RUL model and Isolation Forest anomaly detector, and
    returns structured results for the latest cycle.

    Args:
        engine_id: Integer engine ID (e.g. 1, 42).

    Returns:
        engine_id, latest_cycle, predicted_rul, actual_rul, risk_level,
        anomaly_score, is_anomaly.
    """
    import pandas as pd
    from sqlalchemy import text
    from db.connection import get_engine as get_db_engine

    db_engine = get_db_engine()
    sensor_cols = ", ".join(ACTIVE_SENSORS)

    try:
        with db_engine.connect() as conn:
            df = pd.read_sql(
                text(
                    f"SELECT cycle, {sensor_cols}, rul AS actual_rul "
                    f"FROM sensor_readings "
                    f"WHERE engine_id = :eid "
                    f"ORDER BY cycle DESC LIMIT 5"
                ),
                conn,
                params={"eid": engine_id},
            )
    except Exception as exc:
        return {"error": f"Database error: {exc}"}

    if df.empty:
        return {"error": f"No readings found for engine {engine_id}"}

    df = df.sort_values("cycle").reset_index(drop=True)
    latest = df.iloc[-1]
    X = df[ACTIVE_SENSORS].values

    try:
        rf_model    = _model("random_forest_rul.joblib")
        scaler      = _model("feature_scaler.joblib")
        iso_model   = _model("isolation_forest.joblib")
    except FileNotFoundError as exc:
        return {"error": str(exc)}

    predicted_ruls = rf_model.predict(X).round(1)
    X_scaled       = scaler.transform(X)
    scores         = iso_model.score_samples(X_scaled)
    preds          = iso_model.predict(X_scaled)

    predicted_rul = float(predicted_ruls[-1])
    actual_rul    = int(latest["actual_rul"]) if pd.notna(latest["actual_rul"]) else None

    return {
        "engine_id":     engine_id,
        "latest_cycle":  int(latest["cycle"]),
        "predicted_rul": predicted_rul,
        "actual_rul":    actual_rul,
        "risk_level":    _risk(predicted_rul),
        "anomaly_score": round(float(scores[-1]), 4),
        "is_anomaly":    bool(preds[-1] == -1),
    }


# ---------------------------------------------------------------------------
# Tool 2 — Fleet summary: KPIs
# ---------------------------------------------------------------------------

@mcp.tool()
def get_fleet_summary() -> dict:
    """Return fleet-wide KPIs: engine counts by risk level and average RUL.

    Queries PostgreSQL for the latest cycle per engine and computes
    CRITICAL / WARNING / NORMAL risk distribution and per-dataset stats.

    Returns:
        total_engines, critical, warning, normal, avg_rul, datasets list.
    """
    from sqlalchemy import text
    from db.connection import get_engine as get_db_engine

    db_engine = get_db_engine()

    _latest_cycle_subq = (
        "cycle = (SELECT MAX(s2.cycle) FROM sensor_readings s2 "
        "WHERE s2.engine_id = sensor_readings.engine_id)"
    )

    try:
        with db_engine.connect() as conn:
            risk_rows = conn.execute(text(f"""
                SELECT
                    CASE
                        WHEN rul < 30 THEN 'CRITICAL'
                        WHEN rul < 60 THEN 'WARNING'
                        ELSE 'NORMAL'
                    END                       AS risk_level,
                    COUNT(DISTINCT engine_id) AS engine_count
                FROM sensor_readings
                WHERE {_latest_cycle_subq}
                GROUP BY risk_level
            """)).mappings().fetchall()

            avg_row = conn.execute(text(f"""
                SELECT ROUND(AVG(rul)::numeric, 1) AS avg_rul
                FROM sensor_readings
                WHERE {_latest_cycle_subq}
            """)).mappings().first()

            dataset_rows = conn.execute(text("""
                SELECT
                    e.dataset,
                    COUNT(DISTINCT sr.engine_id)                         AS engines,
                    ROUND(AVG(sr.rul)::numeric, 1)                       AS avg_rul,
                    ROUND(100.0 * SUM(sr.is_anomaly::int) / COUNT(*), 2) AS anomaly_pct
                FROM sensor_readings sr
                JOIN engines e USING (engine_id)
                GROUP BY e.dataset
                ORDER BY e.dataset
            """)).mappings().fetchall()
    except Exception as exc:
        return {"error": f"Database error: {exc}"}

    risk_map = {r["risk_level"]: int(r["engine_count"]) for r in risk_rows}

    return {
        "total_engines": sum(risk_map.values()),
        "critical":  risk_map.get("CRITICAL", 0),
        "warning":   risk_map.get("WARNING",  0),
        "normal":    risk_map.get("NORMAL",   0),
        "avg_rul":   float(avg_row["avg_rul"] or 0) if avg_row else 0.0,
        "datasets": [
            {
                "dataset":     r["dataset"],
                "engines":     int(r["engines"]),
                "avg_rul":     float(r["avg_rul"] or 0),
                "anomaly_pct": float(r["anomaly_pct"] or 0),
            }
            for r in dataset_rows
        ],
    }


# ---------------------------------------------------------------------------
# Tool 3 — Maintenance documentation search (RAG)
# ---------------------------------------------------------------------------

@mcp.tool()
def search_maintenance_docs(query: str) -> str:
    """Search the IntelliOps technical knowledge base using semantic similarity.

    Queries an in-memory Qdrant vector index built from six documentation files:
      maintenance_procedures.txt  — CRITICAL / WARNING / NORMAL response steps
      sensor_guide.txt            — sensor descriptions and diagnostic meaning
      alert_rules.txt             — RUL and anomaly score thresholds
      rul_interpretation.txt      — how to read RUL predictions
      anomaly_detection_guide.txt — Isolation Forest score interpretation
      incident_report_template.txt — maintenance report structure

    Args:
        query: Natural-language question or keyword string.

    Returns:
        Formatted string with the most relevant documentation excerpts.
    """
    try:
        from agents.rag_pipeline import search
        return search(query)
    except Exception as exc:
        return f"Documentation search error: {exc}"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
