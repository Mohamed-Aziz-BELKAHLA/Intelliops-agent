"""
agents/tools.py
---------------
Seven LangChain tools exposed to the LangGraph orchestrator:

  query_database         — natural-language → SQL → PostgreSQL
  detect_anomalies       — Isolation Forest scoring for a given engine
  predict_rul            — Random Forest RUL prediction with risk classification
  predict_rul_lstm       — LSTM deep learning RUL prediction (30-cycle sequence)
  get_system_summary     — fleet-wide health snapshot from PostgreSQL
  search_documentation   — RAG search over technical knowledge base
  query_knowledge_graph  — Neo4j graph queries (topology, risk, similarity)
"""

import os
import re
import logging
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from sqlalchemy import text

load_dotenv()

log = logging.getLogger(__name__)

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

ACTIVE_SENSORS = [
    "sensor_2",  "sensor_3",  "sensor_4",  "sensor_5",  "sensor_6",
    "sensor_7",  "sensor_8",  "sensor_9",  "sensor_11", "sensor_12",
    "sensor_13", "sensor_14", "sensor_15", "sensor_16", "sensor_17",
    "sensor_20", "sensor_21",
]
FEATURE_COLS = ACTIVE_SENSORS  # RF and XGB were trained on these 17 columns

RUL_CRITICAL = 30
RUL_WARNING  = 60

# ---------------------------------------------------------------------------
# DB schema string injected into the NL→SQL prompt
# ---------------------------------------------------------------------------
_DB_SCHEMA = """
PostgreSQL database: intelliops

Tables:
  engines (
      engine_id  SMALLINT PRIMARY KEY,
      dataset    VARCHAR(20),       -- e.g. 'FD001'
      created_at TIMESTAMPTZ
  )

  sensor_readings (
      id            BIGSERIAL PRIMARY KEY,
      engine_id     SMALLINT REFERENCES engines(engine_id),
      cycle         SMALLINT,        -- operating cycle number
      op_setting_1  FLOAT,
      op_setting_2  FLOAT,
      op_setting_3  FLOAT,
      sensor_2  .. sensor_21  FLOAT, -- active sensors; 1,10,18,19 excluded (constant)
      rul           INTEGER,         -- remaining useful life in cycles
      is_anomaly    BOOLEAN,
      anomaly_score FLOAT            -- Isolation Forest score; lower = more anomalous
  )

  anomalies (
      id            BIGSERIAL PRIMARY KEY,
      engine_id     SMALLINT REFERENCES engines(engine_id),
      cycle         SMALLINT,
      anomaly_score FLOAT,
      detected_at   TIMESTAMPTZ
  )

Important notes:
- Use only SELECT statements.
- To get the latest cycle per engine: use MAX(cycle) grouped by engine_id.
- "fleet" means all engines in sensor_readings.
- Risk levels: rul < 30 = critical, rul < 60 = warning, rul >= 60 = normal.
"""

# ---------------------------------------------------------------------------
# Cached model loader — models are loaded once per process
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _load(filename: str):
    path = PROCESSED_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Model '{filename}' not found in {PROCESSED_DIR}. "
            "Run notebook 02_ml_models.ipynb first."
        )
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Tool 1 — Natural-language query → SQL → PostgreSQL
# ---------------------------------------------------------------------------

_NL2SQL_SYSTEM = f"""You are a PostgreSQL expert. Convert the user's natural-language question
into a single valid SELECT statement using ONLY the schema below.
Return ONLY the raw SQL — no markdown fences, no explanation.

Schema:
{_DB_SCHEMA}
"""


def _nl_to_sql(question: str) -> str:
    """Use Groq to translate a natural-language question into a SQL query."""
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0,
    )
    response = llm.invoke([
        SystemMessage(content=_NL2SQL_SYSTEM),
        HumanMessage(content=question),
    ])
    sql = response.content.strip()
    # Strip any accidental markdown fences the model may still add
    sql = re.sub(r"^```(?:sql)?|```$", "", sql, flags=re.MULTILINE).strip()
    return sql


@tool
def query_database(question: str) -> str:
    """Answer questions about the IntelliOps PostgreSQL database using natural language.

    Converts the question to SQL via an LLM, executes it, and returns the results.
    Examples:
      - 'How many engines are in dataset FD001?'
      - 'List the top 5 engines with the lowest average RUL'
      - 'How many anomalies were detected today?'
    """
    from db.queries import QueryRunner

    try:
        sql = _nl_to_sql(question)
        log.info("NL→SQL: %s", sql)
        runner = QueryRunner()
        result = runner.execute_read(sql)
        return f"SQL executed:\n{sql}\n\nResult:\n{result}"
    except FileNotFoundError as exc:
        return f"Model error: {exc}"
    except Exception as exc:
        return f"Error: {exc}"


# ---------------------------------------------------------------------------
# Tool 2 — Anomaly detection for a specific engine
# ---------------------------------------------------------------------------

@tool
def detect_anomalies(engine_id: int) -> str:
    """Detect anomalies for a specific engine using the trained Isolation Forest model.

    Loads the latest sensor readings for the given engine_id from PostgreSQL,
    scores them with the Isolation Forest, and returns per-cycle anomaly status
    plus a summary.

    Args:
        engine_id: The integer engine ID to analyse (e.g. 1, 42).
    """
    from db.queries import QueryRunner
    from db.connection import get_engine as get_db_engine

    try:
        # Fetch all readings for this engine
        db_engine = get_db_engine()
        sensor_cols_sql = ", ".join(ACTIVE_SENSORS)
        with db_engine.connect() as conn:
            df = pd.read_sql(
                text(
                    f"SELECT cycle, {sensor_cols_sql}, rul "
                    f"FROM sensor_readings "
                    f"WHERE engine_id = :eid "
                    f"ORDER BY cycle"
                ),
                conn,
                params={"eid": engine_id},
            )

        if df.empty:
            return f"No sensor readings found for engine {engine_id}."

        # Score with Isolation Forest
        scaler    = _load("feature_scaler.joblib")
        iso_model = _load("isolation_forest.joblib")

        X_scaled = scaler.transform(df[ACTIVE_SENSORS].values)
        scores   = iso_model.score_samples(X_scaled)
        preds    = iso_model.predict(X_scaled)
        is_anom  = preds == -1

        df["anomaly_score"] = scores
        df["is_anomaly"]    = is_anom

        # Build summary
        total        = len(df)
        n_anomalies  = int(is_anom.sum())
        latest       = df.iloc[-1]
        latest_cycle = int(latest["cycle"])
        latest_score = float(latest["anomaly_score"])
        latest_flag  = bool(latest["is_anomaly"])
        latest_rul   = int(latest["rul"]) if pd.notna(latest["rul"]) else "N/A"

        # First anomalous cycle (if any)
        first_anom_cycle = (
            int(df.loc[df["is_anomaly"], "cycle"].iloc[0])
            if n_anomalies > 0 else None
        )

        lines = [
            f"Engine {engine_id} — {total} cycles analysed",
            f"  Anomalies detected : {n_anomalies} ({100*n_anomalies/total:.1f}%)",
            f"  First anomaly cycle: {first_anom_cycle if first_anom_cycle else 'none'}",
            f"  Latest cycle       : {latest_cycle}",
            f"  Latest RUL         : {latest_rul}",
            f"  Latest score       : {latest_score:.4f}  ({'ANOMALY' if latest_flag else 'normal'})",
        ]
        return "\n".join(lines)

    except FileNotFoundError as exc:
        return f"Model not found: {exc}"
    except Exception as exc:
        log.exception("detect_anomalies failed")
        return f"Error: {exc}"


# ---------------------------------------------------------------------------
# Tool 3 — RUL prediction for a specific engine
# ---------------------------------------------------------------------------

def _risk_level(rul: float) -> str:
    if rul < RUL_CRITICAL:
        return "CRITICAL"
    if rul < RUL_WARNING:
        return "WARNING"
    return "NORMAL"


@tool
def predict_rul(engine_id: int) -> str:
    """Predict the Remaining Useful Life (RUL) for a specific engine.

    Loads the latest sensor readings from PostgreSQL, feeds them into the
    trained Random Forest model, and returns the predicted RUL with a risk
    classification (CRITICAL < 30 cycles, WARNING < 60, NORMAL otherwise).

    Args:
        engine_id: The integer engine ID to predict for (e.g. 1, 42).
    """
    from db.connection import get_engine as get_db_engine

    try:
        db_engine = get_db_engine()
        sensor_cols_sql = ", ".join(ACTIVE_SENSORS)

        # Get last 5 cycles so we can show a short trend
        with db_engine.connect() as conn:
            df = pd.read_sql(
                text(
                    f"SELECT cycle, {sensor_cols_sql}, rul AS actual_rul "
                    f"FROM sensor_readings "
                    f"WHERE engine_id = :eid "
                    f"ORDER BY cycle DESC "
                    f"LIMIT 5"
                ),
                conn,
                params={"eid": engine_id},
            )

        if df.empty:
            return f"No sensor readings found for engine {engine_id}."

        df = df.sort_values("cycle").reset_index(drop=True)

        rf_model = _load("random_forest_rul.joblib")
        X = df[ACTIVE_SENSORS].values
        predicted_ruls = rf_model.predict(X).round(1)

        latest        = df.iloc[-1]
        latest_cycle  = int(latest["cycle"])
        latest_pred   = float(predicted_ruls[-1])
        actual_rul    = int(latest["actual_rul"]) if pd.notna(latest["actual_rul"]) else "N/A"
        risk          = _risk_level(latest_pred)

        # Short trend table (last up to 5 cycles)
        trend_lines = ["  cycle  | predicted RUL | actual RUL"]
        trend_lines.append("  -------|---------------|----------")
        for i, row in df.iterrows():
            pred = predicted_ruls[i]
            act  = int(row["actual_rul"]) if pd.notna(row["actual_rul"]) else "N/A"
            trend_lines.append(f"  {int(row['cycle']):5d}  |     {pred:6.1f}    | {act}")

        lines = [
            f"Engine {engine_id} — RUL Prediction",
            f"  Latest cycle    : {latest_cycle}",
            f"  Predicted RUL   : {latest_pred:.1f} cycles",
            f"  Actual RUL      : {actual_rul}",
            f"  Risk level      : {risk}",
            "",
            "  Recent trend (last 5 cycles):",
            *trend_lines,
        ]
        return "\n".join(lines)

    except FileNotFoundError as exc:
        return f"Model not found: {exc}"
    except Exception as exc:
        log.exception("predict_rul failed")
        return f"Error: {exc}"


# ---------------------------------------------------------------------------
# Tool 4 — Fleet-wide system summary
# ---------------------------------------------------------------------------

@tool
def get_system_summary() -> str:
    """Return a high-level fleet health summary from PostgreSQL.

    Reports per-dataset counts of engines, total readings, anomaly rate,
    and average RUL across all engines in the database.
    """
    from db.queries import QueryRunner

    try:
        runner  = QueryRunner()
        summary = runner.system_summary()

        # Also compute risk breakdown (critical / warning / normal)
        risk_sql = """
            SELECT
                CASE
                    WHEN rul < 30 THEN 'CRITICAL'
                    WHEN rul < 60 THEN 'WARNING'
                    ELSE 'NORMAL'
                END                    AS risk_level,
                COUNT(DISTINCT engine_id) AS engines,
                COUNT(*)               AS readings
            FROM sensor_readings
            WHERE cycle = (
                SELECT MAX(s2.cycle)
                FROM sensor_readings s2
                WHERE s2.engine_id = sensor_readings.engine_id
            )
            GROUP BY risk_level
            ORDER BY risk_level
        """
        risk_table = runner.execute_read(risk_sql)

        return (
            "=== Fleet Summary ===\n"
            + summary
            + "\n\n=== Latest-Cycle Risk Breakdown ===\n"
            + risk_table
        )
    except Exception as exc:
        log.exception("get_system_summary failed")
        return f"Error: {exc}"


# ---------------------------------------------------------------------------
# Tool 5 — Documentation search via RAG
# ---------------------------------------------------------------------------

@tool
def search_documentation(query: str) -> str:
    """Search the IntelliOps technical documentation using semantic similarity.

    Retrieves relevant chunks from the six knowledge-base documents:
      - maintenance_procedures.txt  (CRITICAL / WARNING / NORMAL response procedures)
      - sensor_guide.txt            (what each sensor measures and its diagnostic meaning)
      - alert_rules.txt             (RUL and anomaly score thresholds for alerts)
      - rul_interpretation.txt      (how to read and act on RUL predictions)
      - anomaly_detection_guide.txt (Isolation Forest algorithm and score interpretation)
      - incident_report_template.txt (structure for maintenance incident reports)

    Examples:
      - 'What does sensor_14 measure?'
      - 'What should I do when RUL is below 30?'
      - 'How do I interpret an anomaly score of -0.18?'
      - 'What is the procedure for a CRITICAL engine?'
    """
    from agents.rag_pipeline import search

    try:
        return search(query)
    except Exception as exc:
        log.exception("search_documentation failed")
        return f"Documentation search error: {exc}"


# ---------------------------------------------------------------------------
# Tool 6 — Neo4j knowledge graph queries
# ---------------------------------------------------------------------------

@tool
def query_knowledge_graph(query: str) -> str:
    """Query the Neo4j knowledge graph for engine topology, component risk,
    and similarity analysis.

    Use for questions about:
      - Engine topology / neighbours: sensors, components, and alerts linked to
        a specific engine (e.g. 'What are the neighbours of engine 42?',
        'Show the topology of engine 7')
      - Similar engines: engines in the same dataset with comparable RUL
        (e.g. 'Find engines similar to engine 15', 'Which engines are like engine 3?')
      - Critical engines graph: engines with RUL < 30 and their alert counts
        (e.g. 'Show critical engines in the graph', 'Critical engine topology')
      - Component risk map: which subsystems accumulate the most fleet-wide alerts
        (e.g. 'Component risk map', 'Which components have the most alerts?')

    Args:
        query: Natural-language question about engine relationships or topology.
    """
    from graph.queries import (
        get_engine_neighbors,
        get_critical_engines_graph,
        get_component_risk_map,
        find_similar_engines,
    )

    q = query.lower()
    engine_match = re.search(r"engine[_\s]*(\d+)", q)
    engine_id    = int(engine_match.group(1)) if engine_match else None

    try:
        if "similar" in q or "like engine" in q:
            if engine_id:
                return find_similar_engines(engine_id)
            return "Please specify an engine ID (e.g. 'find engines similar to engine 42')."

        if any(kw in q for kw in ("critical", "rul < 30", "urgent")):
            return get_critical_engines_graph()

        if any(kw in q for kw in ("risk map", "component risk", "riskiest", "most alerts")):
            return get_component_risk_map()

        if engine_id:
            return get_engine_neighbors(engine_id)

        if any(kw in q for kw in ("component", "risk", "subsystem")):
            return get_component_risk_map()

        return (
            "Please specify one of:\n"
            "  • 'Engine neighbours for engine <id>' — topology of a specific engine\n"
            "  • 'Similar engines to engine <id>' — engines with comparable RUL\n"
            "  • 'Critical engines graph' — all engines with RUL < 30\n"
            "  • 'Component risk map' — components ranked by fleet-wide alert count"
        )

    except Exception as exc:
        log.exception("query_knowledge_graph failed")
        return f"Knowledge graph error: {exc}"


# ---------------------------------------------------------------------------
# Tool 7 — LSTM deep learning RUL prediction
# ---------------------------------------------------------------------------

@tool
def predict_rul_lstm(engine_id: int) -> str:
    """Predict Remaining Useful Life using the LSTM deep learning model.

    Fetches up to the last 30 sensor-reading cycles from PostgreSQL, builds a
    30-cycle input sequence (left-padding with zeros when fewer cycles exist),
    and runs inference through the trained LSTM model.

    Use alongside predict_rul to compare deep learning vs Random Forest.

    Args:
        engine_id: The integer engine ID to predict for (e.g. 1, 42).
    """
    from db.connection import get_engine as get_db_engine
    from models.lstm_rul import LSTM_SENSORS, SEQ_LEN, predict_sequence

    try:
        db_engine = get_db_engine()
        sensor_cols_sql = ", ".join(LSTM_SENSORS)

        with db_engine.connect() as conn:
            df = pd.read_sql(
                text(
                    f"SELECT cycle, {sensor_cols_sql}, rul AS actual_rul "
                    f"FROM sensor_readings "
                    f"WHERE engine_id = :eid "
                    f"ORDER BY cycle DESC "
                    f"LIMIT :n"
                ),
                conn,
                params={"eid": engine_id, "n": SEQ_LEN},
            )

        if df.empty:
            return f"No sensor readings found for engine {engine_id}."

        df = df.sort_values("cycle").reset_index(drop=True)

        predicted_rul = predict_sequence(df)
        latest        = df.iloc[-1]
        latest_cycle  = int(latest["cycle"])
        actual_rul    = int(latest["actual_rul"]) if pd.notna(latest["actual_rul"]) else "N/A"
        risk          = _risk_level(predicted_rul)
        cycles_used   = len(df)
        padded        = cycles_used < SEQ_LEN

        lines = [
            f"Engine {engine_id} — LSTM RUL Prediction",
            f"  Latest cycle    : {latest_cycle}",
            f"  Predicted RUL   : {predicted_rul:.1f} cycles",
            f"  Actual RUL      : {actual_rul}",
            f"  Risk level      : {risk}",
            f"  Model           : LSTM (deep learning, 30-cycle sequence)",
            f"  Input cycles    : {cycles_used}/{SEQ_LEN}"
            + (" [left-padded with zeros]" if padded else ""),
        ]
        return "\n".join(lines)

    except FileNotFoundError as exc:
        return f"Model not found: {exc}"
    except Exception as exc:
        log.exception("predict_rul_lstm failed")
        return f"Error: {exc}"


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

def get_tools() -> list:
    return [
        query_database,
        detect_anomalies,
        predict_rul,
        predict_rul_lstm,
        get_system_summary,
        search_documentation,
        query_knowledge_graph,
    ]
