"""
db/insert_data.py
-----------------
Loads data/processed/train_FD001_cleaned.csv, scores it with the saved
Isolation Forest model, then bulk-inserts everything into PostgreSQL.

Usage:
    python -m db.insert_data                  # default dataset FD001
    python -m db.insert_data --dataset FD002  # other sub-dataset
    python -m db.insert_data --force          # truncate & re-insert

The script is idempotent by default: rows that already exist
(unique on engine_id + cycle) are silently skipped.
"""

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sqlalchemy.dialects.postgresql import insert as pg_insert

# Ensure project root is on the path when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from db.connection import get_engine, test_connection
from db.queries import (
    ACTIVE_SENSORS,
    Anomaly,
    Engine,
    SensorReading,
    create_all_tables,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
BATCH_SIZE    = 2_000

OP_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
ALL_FEATURE_COLS = OP_COLS + ACTIVE_SENSORS


# ---------------------------------------------------------------------------
# Load assets
# ---------------------------------------------------------------------------

def load_csv(dataset: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"train_{dataset}_cleaned.csv"
    if not path.exists():
        log.error("CSV not found: %s", path)
        sys.exit(1)
    df = pd.read_csv(path)
    log.info("Loaded %s rows from %s", f"{len(df):,}", path.name)
    return df


def load_model(name: str):
    path = PROCESSED_DIR / name
    if not path.exists():
        log.error("Model not found: %s — run notebook 02_ml_models first.", path)
        sys.exit(1)
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    scaler    = load_model("feature_scaler.joblib")
    iso_model = load_model("isolation_forest.joblib")

    X = df[ACTIVE_SENSORS].values
    X_scaled = scaler.transform(X)

    df = df.copy()
    df["anomaly_score"] = iso_model.score_samples(X_scaled)
    df["is_anomaly"]    = (iso_model.predict(X_scaled) == -1)
    log.info(
        "Anomaly scoring done — %s anomalies flagged (%.1f%%)",
        int(df["is_anomaly"].sum()),
        100 * df["is_anomaly"].mean(),
    )
    return df


# ---------------------------------------------------------------------------
# Insert helpers
# ---------------------------------------------------------------------------

def _batch(iterable, n: int):
    it = list(iterable)
    for i in range(0, len(it), n):
        yield it[i : i + n]


def insert_engines(df: pd.DataFrame, dataset: str, conn) -> None:
    engine_ids = df["engine_id"].unique().tolist()
    rows = [{"engine_id": int(eid), "dataset": dataset} for eid in sorted(engine_ids)]
    stmt = pg_insert(Engine).values(rows).on_conflict_do_nothing(index_elements=["engine_id"])
    conn.execute(stmt)
    log.info("Upserted %d engine rows.", len(rows))


def insert_sensor_readings(df: pd.DataFrame, conn) -> int:
    keep_cols = ["engine_id", "cycle"] + ALL_FEATURE_COLS + ["RUL", "is_anomaly", "anomaly_score"]
    rename_map = {"RUL": "rul"}
    sub = df[keep_cols].rename(columns=rename_map)

    # Cast to correct Python types for psycopg2
    sub["engine_id"]     = sub["engine_id"].astype(int)
    sub["cycle"]         = sub["cycle"].astype(int)
    sub["rul"]           = sub["rul"].astype(int)
    sub["is_anomaly"]    = sub["is_anomaly"].astype(bool)
    sub["anomaly_score"] = sub["anomaly_score"].astype(float)

    records = sub.to_dict(orient="records")
    inserted = 0
    for batch in _batch(records, BATCH_SIZE):
        stmt = (
            pg_insert(SensorReading)
            .values(batch)
            .on_conflict_do_nothing(constraint="uq_reading_engine_cycle")
        )
        result = conn.execute(stmt)
        inserted += result.rowcount
    log.info("Inserted %s sensor reading rows (%s skipped as duplicates).",
             f"{inserted:,}", f"{len(records) - inserted:,}")
    return inserted


def insert_anomalies(df: pd.DataFrame, conn) -> int:
    now = datetime.now(timezone.utc)
    anomalous = df[df["is_anomaly"]].copy()
    if anomalous.empty:
        log.info("No anomalies to insert.")
        return 0

    records = [
        {
            "engine_id":     int(row.engine_id),
            "cycle":         int(row.cycle),
            "anomaly_score": float(row.anomaly_score),
            "detected_at":   now,
        }
        for row in anomalous.itertuples(index=False)
    ]
    inserted = 0
    for batch in _batch(records, BATCH_SIZE):
        stmt = pg_insert(Anomaly).values(batch)
        result = conn.execute(stmt)
        inserted += result.rowcount
    log.info("Inserted %s anomaly rows.", f"{inserted:,}")
    return inserted


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(dataset: str = "FD001", force: bool = False) -> None:
    log.info("=== IntelliOps data insertion started ===")

    if not test_connection():
        log.error("Cannot reach the database. Check your .env credentials.")
        sys.exit(1)

    create_all_tables()

    df = load_csv(dataset)
    df = score_anomalies(df)

    engine = get_engine()

    with engine.begin() as conn:
        if force:
            # Delete existing data for this dataset so re-insertion is clean
            from sqlalchemy import text
            conn.execute(
                text(
                    "DELETE FROM sensor_readings WHERE engine_id IN "
                    "(SELECT engine_id FROM engines WHERE dataset = :ds)"
                ),
                {"ds": dataset},
            )
            conn.execute(
                text("DELETE FROM anomalies WHERE engine_id IN "
                     "(SELECT engine_id FROM engines WHERE dataset = :ds)"),
                {"ds": dataset},
            )
            conn.execute(
                text("DELETE FROM engines WHERE dataset = :ds"),
                {"ds": dataset},
            )
            log.info("Existing data for dataset '%s' cleared (--force).", dataset)

        insert_engines(df, dataset, conn)
        insert_sensor_readings(df, conn)
        insert_anomalies(df, conn)

    log.info("=== Insertion complete ===")

    # Quick summary query
    from db.queries import QueryRunner
    summary = QueryRunner().system_summary()
    print("\n--- Database summary ---")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Insert CMAPSS data into PostgreSQL.")
    parser.add_argument("--dataset", default="FD001", help="Sub-dataset name, e.g. FD001 (default)")
    parser.add_argument("--force",   action="store_true", help="Delete & re-insert data for this dataset")
    args = parser.parse_args()
    run(dataset=args.dataset, force=args.force)
