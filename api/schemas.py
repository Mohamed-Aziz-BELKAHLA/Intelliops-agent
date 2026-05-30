from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel


class RiskLevel(str, Enum):
    CRITICAL = "CRITICAL"
    WARNING = "WARNING"
    NORMAL = "NORMAL"


# ---------------------------------------------------------------------------
# Engine schemas
# ---------------------------------------------------------------------------

class EngineListItem(BaseModel):
    engine_id: int
    dataset: str
    rul: Optional[int] = None
    status: RiskLevel
    latest_cycle: Optional[int] = None


class SensorReadingOut(BaseModel):
    cycle: int
    rul: Optional[int] = None
    is_anomaly: Optional[bool] = None
    anomaly_score: Optional[float] = None
    op_setting_1: Optional[float] = None
    op_setting_2: Optional[float] = None
    op_setting_3: Optional[float] = None
    sensor_2: Optional[float] = None
    sensor_3: Optional[float] = None
    sensor_4: Optional[float] = None
    sensor_5: Optional[float] = None
    sensor_6: Optional[float] = None
    sensor_7: Optional[float] = None
    sensor_8: Optional[float] = None
    sensor_9: Optional[float] = None
    sensor_11: Optional[float] = None
    sensor_12: Optional[float] = None
    sensor_13: Optional[float] = None
    sensor_14: Optional[float] = None
    sensor_15: Optional[float] = None
    sensor_16: Optional[float] = None
    sensor_17: Optional[float] = None
    sensor_20: Optional[float] = None
    sensor_21: Optional[float] = None


class EngineDetail(BaseModel):
    engine_id: int
    dataset: str
    rul: Optional[int] = None
    status: RiskLevel
    latest_cycle: Optional[int] = None
    total_readings: int
    readings: List[SensorReadingOut]


# ---------------------------------------------------------------------------
# RUL schemas
# ---------------------------------------------------------------------------

class RULTrendPoint(BaseModel):
    cycle: int
    predicted_rul: float
    actual_rul: Optional[int] = None


class RULResponse(BaseModel):
    engine_id: int
    latest_cycle: int
    predicted_rul: float
    actual_rul: Optional[int] = None
    risk_level: RiskLevel
    trend: List[RULTrendPoint]


# ---------------------------------------------------------------------------
# Anomaly schemas
# ---------------------------------------------------------------------------

class AnomalyRecord(BaseModel):
    id: int
    cycle: int
    anomaly_score: float
    detected_at: datetime


class AnomaliesResponse(BaseModel):
    engine_id: int
    total_anomalies: int
    anomalies: List[AnomalyRecord]


# ---------------------------------------------------------------------------
# Fleet schemas
# ---------------------------------------------------------------------------

class DatasetStats(BaseModel):
    dataset: str
    engines: int
    total_readings: int
    anomaly_count: int
    avg_rul: float
    anomaly_pct: float


class FleetSummary(BaseModel):
    total_engines: int
    critical: int
    warning: int
    normal: int
    avg_rul: float
    datasets: List[DatasetStats]


class FleetAlert(BaseModel):
    engine_id: int
    dataset: str
    rul: int
    status: RiskLevel
    latest_cycle: int


class AlertsResponse(BaseModel):
    count: int
    alerts: List[FleetAlert]


# ---------------------------------------------------------------------------
# Agent schemas
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    response: str


# ---------------------------------------------------------------------------
# Graph schemas
# ---------------------------------------------------------------------------

class EngineGraphResponse(BaseModel):
    engine_id: int
    result: str


class ComponentRiskResponse(BaseModel):
    result: str
