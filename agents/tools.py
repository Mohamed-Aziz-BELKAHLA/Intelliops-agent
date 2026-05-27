from langchain_core.tools import tool
from db.queries import QueryRunner


@tool
def query_database(sql: str) -> str:
    """Execute a read-only SQL query against the operations database and return results."""
    runner = QueryRunner()
    return runner.execute_read(sql)


@tool
def detect_anomalies(metric_name: str, window_hours: int = 24) -> str:
    """Detect anomalies in a named metric over the given look-back window (hours)."""
    from models.anomaly_detector import AnomalyDetector
    import pandas as pd

    runner = QueryRunner()
    df = runner.fetch_metric(metric_name, window_hours)
    if df.empty:
        return f"No data found for metric '{metric_name}' in the last {window_hours} hours."

    detector = AnomalyDetector()
    anomalies = detector.detect(df)
    count = int(anomalies["anomaly"].sum())
    return f"Detected {count} anomaly/anomalies in '{metric_name}' over the last {window_hours} hours."


@tool
def get_system_summary() -> str:
    """Return a high-level summary of current system health metrics."""
    runner = QueryRunner()
    return runner.system_summary()


def get_tools() -> list:
    return [query_database, detect_anomalies, get_system_summary]
