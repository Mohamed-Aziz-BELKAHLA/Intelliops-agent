from fastapi import APIRouter
from sqlalchemy import text

from api.schemas import AlertsResponse, DatasetStats, FleetAlert, FleetSummary, RiskLevel

router = APIRouter(prefix="/fleet", tags=["fleet"])


def _get_db():
    from db.connection import get_engine as get_db_engine
    return get_db_engine()


# ---------------------------------------------------------------------------
# GET /fleet/summary
# ---------------------------------------------------------------------------

@router.get("/summary", response_model=FleetSummary)
async def fleet_summary():
    """Return fleet-wide KPIs: counts by risk level, average RUL, and per-dataset stats."""
    db = _get_db()

    with db.connect() as conn:
        # Per-dataset stats
        dataset_rows = conn.execute(text("""
            SELECT
                e.dataset,
                COUNT(DISTINCT sr.engine_id)                          AS engines,
                COUNT(*)                                              AS total_readings,
                SUM(sr.is_anomaly::int)                               AS anomaly_count,
                ROUND(AVG(sr.rul)::numeric, 1)                        AS avg_rul,
                ROUND(100.0 * SUM(sr.is_anomaly::int) / COUNT(*), 2)  AS anomaly_pct
            FROM sensor_readings sr
            JOIN engines e USING (engine_id)
            GROUP BY e.dataset
            ORDER BY e.dataset
        """)).mappings().fetchall()

        # Risk breakdown on latest cycle per engine
        risk_rows = conn.execute(text("""
            SELECT
                CASE
                    WHEN rul < 30 THEN 'CRITICAL'
                    WHEN rul < 60 THEN 'WARNING'
                    ELSE 'NORMAL'
                END                       AS risk_level,
                COUNT(DISTINCT engine_id) AS engine_count
            FROM sensor_readings
            WHERE cycle = (
                SELECT MAX(s2.cycle)
                FROM sensor_readings s2
                WHERE s2.engine_id = sensor_readings.engine_id
            )
            GROUP BY risk_level
        """)).mappings().fetchall()

        avg_rul_row = conn.execute(text("""
            SELECT ROUND(AVG(rul)::numeric, 1) AS avg_rul
            FROM sensor_readings
            WHERE cycle = (
                SELECT MAX(s2.cycle)
                FROM sensor_readings s2
                WHERE s2.engine_id = sensor_readings.engine_id
            )
        """)).mappings().first()

    risk_map = {r["risk_level"]: int(r["engine_count"]) for r in risk_rows}
    total = sum(risk_map.values())

    datasets = [
        DatasetStats(
            dataset=r["dataset"],
            engines=int(r["engines"]),
            total_readings=int(r["total_readings"]),
            anomaly_count=int(r["anomaly_count"] or 0),
            avg_rul=float(r["avg_rul"] or 0),
            anomaly_pct=float(r["anomaly_pct"] or 0),
        )
        for r in dataset_rows
    ]

    return FleetSummary(
        total_engines=total,
        critical=risk_map.get("CRITICAL", 0),
        warning=risk_map.get("WARNING", 0),
        normal=risk_map.get("NORMAL", 0),
        avg_rul=float(avg_rul_row["avg_rul"] or 0) if avg_rul_row else 0.0,
        datasets=datasets,
    )


# ---------------------------------------------------------------------------
# GET /fleet/alerts
# ---------------------------------------------------------------------------

@router.get("/alerts", response_model=AlertsResponse)
async def fleet_alerts():
    """Return all active alerts: engines whose latest-cycle RUL is CRITICAL or WARNING."""
    db = _get_db()

    with db.connect() as conn:
        rows = conn.execute(text("""
            SELECT DISTINCT ON (sr.engine_id)
                sr.engine_id,
                e.dataset,
                sr.rul,
                sr.cycle AS latest_cycle
            FROM sensor_readings sr
            JOIN engines e ON e.engine_id = sr.engine_id
            WHERE sr.rul < 60
            ORDER BY sr.engine_id, sr.cycle DESC
        """)).mappings().fetchall()

    alerts = [
        FleetAlert(
            engine_id=r["engine_id"],
            dataset=r["dataset"],
            rul=int(r["rul"]),
            status=RiskLevel.CRITICAL if r["rul"] < 30 else RiskLevel.WARNING,
            latest_cycle=int(r["latest_cycle"]),
        )
        for r in rows
    ]
    alerts.sort(key=lambda a: a.rul)

    return AlertsResponse(count=len(alerts), alerts=alerts)
