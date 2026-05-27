import pandas as pd
from datetime import datetime, timezone
from sqlalchemy import (
    BigInteger, Boolean, Column, DateTime, Float,
    Integer, SmallInteger, String, text,
    UniqueConstraint, ForeignKey,
)
from sqlalchemy.orm import relationship
from .connection import Base, get_engine


# ---------------------------------------------------------------------------
# ORM Models
# ---------------------------------------------------------------------------

class Engine(Base):
    __tablename__ = "engines"

    engine_id  = Column(SmallInteger, primary_key=True)
    dataset    = Column(String(20),   nullable=False, default="FD001")
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    readings   = relationship("SensorReading", back_populates="engine", cascade="all, delete-orphan")
    anomalies  = relationship("Anomaly",        back_populates="engine", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Engine id={self.engine_id} dataset={self.dataset}>"


class SensorReading(Base):
    __tablename__ = "sensor_readings"
    __table_args__ = (UniqueConstraint("engine_id", "cycle", name="uq_reading_engine_cycle"),)

    id          = Column(BigInteger, primary_key=True, autoincrement=True)
    engine_id   = Column(SmallInteger, ForeignKey("engines.engine_id", ondelete="CASCADE"), nullable=False, index=True)
    cycle       = Column(SmallInteger, nullable=False)

    op_setting_1 = Column(Float)
    op_setting_2 = Column(Float)
    op_setting_3 = Column(Float)

    # Active sensors — constant sensors (1, 10, 18, 19) excluded
    sensor_2  = Column(Float)
    sensor_3  = Column(Float)
    sensor_4  = Column(Float)
    sensor_5  = Column(Float)
    sensor_6  = Column(Float)
    sensor_7  = Column(Float)
    sensor_8  = Column(Float)
    sensor_9  = Column(Float)
    sensor_11 = Column(Float)
    sensor_12 = Column(Float)
    sensor_13 = Column(Float)
    sensor_14 = Column(Float)
    sensor_15 = Column(Float)
    sensor_16 = Column(Float)
    sensor_17 = Column(Float)
    sensor_20 = Column(Float)
    sensor_21 = Column(Float)

    rul           = Column(Integer)
    is_anomaly    = Column(Boolean, default=False)
    anomaly_score = Column(Float)

    engine = relationship("Engine", back_populates="readings")


class Anomaly(Base):
    __tablename__ = "anomalies"

    id            = Column(BigInteger, primary_key=True, autoincrement=True)
    engine_id     = Column(SmallInteger, ForeignKey("engines.engine_id", ondelete="CASCADE"), nullable=False, index=True)
    cycle         = Column(SmallInteger, nullable=False)
    anomaly_score = Column(Float)
    detected_at   = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    engine = relationship("Engine", back_populates="anomalies")


# ---------------------------------------------------------------------------
# Schema helpers
# ---------------------------------------------------------------------------

def create_all_tables() -> None:
    """Create all tables (no-op if they already exist)."""
    engine = get_engine()
    Base.metadata.create_all(engine)
    print("Tables created (or already exist): engines, sensor_readings, anomalies")


def drop_all_tables() -> None:
    """Drop all managed tables — use with care."""
    engine = get_engine()
    Base.metadata.drop_all(engine)
    print("All tables dropped.")


# ---------------------------------------------------------------------------
# QueryRunner — used by the LangGraph agent tools
# ---------------------------------------------------------------------------

ACTIVE_SENSORS = [
    "sensor_2",  "sensor_3",  "sensor_4",  "sensor_5",  "sensor_6",
    "sensor_7",  "sensor_8",  "sensor_9",  "sensor_11", "sensor_12",
    "sensor_13", "sensor_14", "sensor_15", "sensor_16", "sensor_17",
    "sensor_20", "sensor_21",
]


class QueryRunner:
    def __init__(self):
        self.engine = get_engine()

    def execute_read(self, sql: str) -> str:
        sql = sql.strip()
        lowered = sql.lower()
        if any(kw in lowered for kw in ("insert", "update", "delete", "drop", "truncate", "alter")):
            return "Error: Only SELECT queries are permitted."
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(sql))
                rows = result.fetchmany(100)
                cols = list(result.keys())
                df = pd.DataFrame(rows, columns=cols)
                return df.to_string(index=False) if not df.empty else "Query returned no rows."
        except Exception as exc:
            return f"Query error: {exc}"

    def fetch_sensor_readings(self, engine_id: int) -> pd.DataFrame:
        sql = text(
            "SELECT cycle, rul, is_anomaly, anomaly_score "
            "FROM sensor_readings WHERE engine_id = :eid ORDER BY cycle"
        )
        with self.engine.connect() as conn:
            return pd.read_sql(sql, conn, params={"eid": engine_id})

    def fetch_metric(self, metric_name: str, window_hours: int = 24) -> pd.DataFrame:
        sql = text(
            f"SELECT cycle AS recorded_at, {metric_name} AS value "
            f"FROM sensor_readings "
            f"ORDER BY engine_id, cycle"
        )
        try:
            with self.engine.connect() as conn:
                return pd.read_sql(sql, conn)
        except Exception:
            return pd.DataFrame()

    def system_summary(self) -> str:
        sql = """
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
        """
        return self.execute_read(sql)
