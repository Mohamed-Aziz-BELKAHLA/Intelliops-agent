from typing import List, Optional

import pandas as pd
from fastapi import APIRouter, HTTPException
from sqlalchemy import text

from api.schemas import (
    AnomaliesResponse,
    AnomalyRecord,
    EngineDetail,
    EngineListItem,
    RiskLevel,
    RULResponse,
    RULTrendPoint,
    SensorReadingOut,
)

router = APIRouter(prefix="/engines", tags=["engines"])

ACTIVE_SENSORS = [
    "sensor_2",  "sensor_3",  "sensor_4",  "sensor_5",  "sensor_6",
    "sensor_7",  "sensor_8",  "sensor_9",  "sensor_11", "sensor_12",
    "sensor_13", "sensor_14", "sensor_15", "sensor_16", "sensor_17",
    "sensor_20", "sensor_21",
]


def _risk(rul: Optional[int]) -> RiskLevel:
    if rul is None:
        return RiskLevel.NORMAL
    if rul < 30:
        return RiskLevel.CRITICAL
    if rul < 60:
        return RiskLevel.WARNING
    return RiskLevel.NORMAL


def _get_db():
    from db.connection import get_engine as get_db_engine
    return get_db_engine()


# ---------------------------------------------------------------------------
# GET /engines
# ---------------------------------------------------------------------------

@router.get("", response_model=List[EngineListItem])
async def list_engines():
    """List all engines with their latest-cycle RUL and risk status."""
    db = _get_db()
    sql = text("""
        SELECT DISTINCT ON (e.engine_id)
            e.engine_id,
            e.dataset,
            sr.cycle  AS latest_cycle,
            sr.rul
        FROM engines e
        LEFT JOIN sensor_readings sr ON sr.engine_id = e.engine_id
        ORDER BY e.engine_id, sr.cycle DESC NULLS LAST
    """)
    with db.connect() as conn:
        rows = conn.execute(sql).mappings().fetchall()

    return [
        EngineListItem(
            engine_id=r["engine_id"],
            dataset=r["dataset"],
            rul=r["rul"],
            status=_risk(r["rul"]),
            latest_cycle=r["latest_cycle"],
        )
        for r in rows
    ]


# ---------------------------------------------------------------------------
# GET /engines/{engine_id}
# ---------------------------------------------------------------------------

@router.get("/{engine_id}", response_model=EngineDetail)
async def get_engine(engine_id: int):
    """Return engine metadata and its last 20 sensor readings."""
    db = _get_db()

    with db.connect() as conn:
        engine_row = conn.execute(
            text("SELECT engine_id, dataset FROM engines WHERE engine_id = :eid"),
            {"eid": engine_id},
        ).mappings().first()

        if engine_row is None:
            raise HTTPException(status_code=404, detail=f"Engine {engine_id} not found")

        total_row = conn.execute(
            text("SELECT COUNT(*) AS cnt FROM sensor_readings WHERE engine_id = :eid"),
            {"eid": engine_id},
        ).mappings().first()

        sensor_cols = ", ".join(
            [f"op_setting_1", "op_setting_2", "op_setting_3"] + ACTIVE_SENSORS
        )
        readings_rows = conn.execute(
            text(f"""
                SELECT cycle, {sensor_cols}, rul, is_anomaly, anomaly_score
                FROM sensor_readings
                WHERE engine_id = :eid
                ORDER BY cycle DESC
                LIMIT 20
            """),
            {"eid": engine_id},
        ).mappings().fetchall()

    readings = [SensorReadingOut(**dict(r)) for r in readings_rows]
    latest_rul = readings[0].rul if readings else None

    return EngineDetail(
        engine_id=engine_row["engine_id"],
        dataset=engine_row["dataset"],
        rul=latest_rul,
        status=_risk(latest_rul),
        latest_cycle=readings[0].cycle if readings else None,
        total_readings=total_row["cnt"],
        readings=readings,
    )


# ---------------------------------------------------------------------------
# GET /engines/{engine_id}/rul
# ---------------------------------------------------------------------------

@router.get("/{engine_id}/rul", response_model=RULResponse)
async def get_engine_rul(engine_id: int):
    """Predict RUL for an engine using the trained Random Forest model."""
    from agents.tools import _load

    db = _get_db()
    sensor_cols_sql = ", ".join(ACTIVE_SENSORS)

    with db.connect() as conn:
        df = pd.read_sql(
            text(f"""
                SELECT cycle, {sensor_cols_sql}, rul AS actual_rul
                FROM sensor_readings
                WHERE engine_id = :eid
                ORDER BY cycle DESC
                LIMIT 5
            """),
            conn,
            params={"eid": engine_id},
        )

    if df.empty:
        raise HTTPException(status_code=404, detail=f"No readings for engine {engine_id}")

    df = df.sort_values("cycle").reset_index(drop=True)

    try:
        rf_model = _load("random_forest_rul.joblib")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Model unavailable: {exc}")

    predicted_ruls = rf_model.predict(df[ACTIVE_SENSORS].values).round(1)

    latest = df.iloc[-1]
    latest_pred = float(predicted_ruls[-1])
    actual_rul = int(latest["actual_rul"]) if pd.notna(latest["actual_rul"]) else None

    trend = [
        RULTrendPoint(
            cycle=int(row["cycle"]),
            predicted_rul=float(predicted_ruls[i]),
            actual_rul=int(row["actual_rul"]) if pd.notna(row["actual_rul"]) else None,
        )
        for i, row in df.iterrows()
    ]

    return RULResponse(
        engine_id=engine_id,
        latest_cycle=int(latest["cycle"]),
        predicted_rul=latest_pred,
        actual_rul=actual_rul,
        risk_level=_risk(int(latest_pred)),
        trend=trend,
    )


# ---------------------------------------------------------------------------
# GET /engines/{engine_id}/anomalies
# ---------------------------------------------------------------------------

@router.get("/{engine_id}/anomalies", response_model=AnomaliesResponse)
async def get_engine_anomalies(engine_id: int):
    """Return anomaly history for an engine from the anomalies table."""
    db = _get_db()

    with db.connect() as conn:
        exists = conn.execute(
            text("SELECT 1 FROM engines WHERE engine_id = :eid"),
            {"eid": engine_id},
        ).first()
        if exists is None:
            raise HTTPException(status_code=404, detail=f"Engine {engine_id} not found")

        rows = conn.execute(
            text("""
                SELECT id, cycle, anomaly_score, detected_at
                FROM anomalies
                WHERE engine_id = :eid
                ORDER BY cycle DESC
                LIMIT 100
            """),
            {"eid": engine_id},
        ).mappings().fetchall()

    anomalies = [AnomalyRecord(**dict(r)) for r in rows]
    return AnomaliesResponse(
        engine_id=engine_id,
        total_anomalies=len(anomalies),
        anomalies=anomalies,
    )
