import pandas as pd
from sqlalchemy import text
from .connection import get_engine


class QueryRunner:
    def __init__(self):
        self.engine = get_engine()

    def execute_read(self, sql: str) -> str:
        """Execute a read-only SQL query and return results as a formatted string."""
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

    def fetch_metric(self, metric_name: str, window_hours: int = 24) -> pd.DataFrame:
        """Fetch time-series data for a named metric from the metrics table."""
        sql = text(
            """
            SELECT recorded_at, value
            FROM metrics
            WHERE name = :metric
              AND recorded_at >= NOW() - INTERVAL ':hours hours'
            ORDER BY recorded_at
            """
        )
        try:
            with self.engine.connect() as conn:
                return pd.read_sql(sql, conn, params={"metric": metric_name, "hours": window_hours})
        except Exception:
            return pd.DataFrame()

    def system_summary(self) -> str:
        """Return a high-level system health summary."""
        sql = """
            SELECT name, AVG(value) AS avg_val, MAX(value) AS max_val, COUNT(*) AS samples
            FROM metrics
            WHERE recorded_at >= NOW() - INTERVAL '1 hour'
            GROUP BY name
            ORDER BY name
        """
        return self.execute_read(sql)
