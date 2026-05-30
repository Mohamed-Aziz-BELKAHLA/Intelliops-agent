"""graph/populate_graph.py — Populate the Neo4j knowledge graph.

Inserts engines, sensors, components, alerts, and all relationships.
Falls back to mock data when PostgreSQL is unavailable.

Usage:
    python graph/populate_graph.py
    python graph/populate_graph.py --clear     # wipe graph first
    python -m graph.populate_graph
"""

import argparse
import sys
import os

# Allow running as a top-level script from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from graph.neo4j_connection import get_driver
from graph.schema import (
    SENSORS,
    COMPONENTS,
    SENSOR_COMPONENT_MAP,
    MAINTENANCE_ACTIONS,
    SEVERITY_ACTIONS,
    RULE_COMPONENT_MAP,
    create_schema,
)

load_dotenv()

_ALERT_LIMIT = 500   # max alerts pulled from PostgreSQL
_BATCH       = 500   # UNWIND batch size for relationship creation


# ---------------------------------------------------------------------------
# Data loaders (PostgreSQL with mock fallback)
# ---------------------------------------------------------------------------

def _load_engines_pg() -> pd.DataFrame:
    from db.connection import get_engine as get_db
    from sqlalchemy import text

    with get_db().connect() as conn:
        return pd.read_sql(
            text("""
                SELECT DISTINCT ON (engine_id)
                    sr.engine_id,
                    e.dataset,
                    sr.rul
                FROM sensor_readings sr
                JOIN engines e USING (engine_id)
                ORDER BY engine_id, cycle DESC
            """),
            conn,
        )


def _mock_engines() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n   = 100
    ruls = np.concatenate([
        rng.integers(0,  30,  15),
        rng.integers(30, 60,  20),
        rng.integers(60, 200, 65),
    ])
    rng.shuffle(ruls)
    return pd.DataFrame({
        "engine_id": np.arange(1, n + 1),
        "dataset":   rng.choice(["FD001", "FD002", "FD003", "FD004"], n),
        "rul":       ruls.clip(0),
    })


def _load_alerts_pg() -> pd.DataFrame:
    from db.connection import get_engine as get_db
    from sqlalchemy import text

    with get_db().connect() as conn:
        return pd.read_sql(
            text("""
                SELECT engine_id, cycle, anomaly_score
                FROM anomalies
                ORDER BY anomaly_score ASC
                LIMIT :lim
            """),
            conn,
            params={"lim": _ALERT_LIMIT},
        )


def _mock_alerts(engines_df: pd.DataFrame) -> pd.DataFrame:
    rng  = np.random.default_rng(7)
    rows = []
    for _, row in engines_df.iterrows():
        for _ in range(int(rng.integers(1, 6))):
            cycle = int(rng.integers(10, 200))
            rows.append({
                "engine_id":    int(row["engine_id"]),
                "cycle":        cycle,
                "anomaly_score": float(rng.uniform(-0.25, -0.05)),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Classification helpers
# ---------------------------------------------------------------------------

def _classify(score: float) -> tuple[str, str]:
    """Return (severity, rule_id) from a raw Isolation Forest score."""
    if score < -0.15:
        return "CRITICAL", "RULE-SEVERE-001"
    if score < -0.08:
        return "WARNING",  "RULE-WARN-002"
    return "INFO",     "RULE-INFO-003"


def _status(rul: float) -> str:
    if rul < 30:
        return "CRITICAL"
    if rul < 60:
        return "WARNING"
    return "NORMAL"


# ---------------------------------------------------------------------------
# Batch helper
# ---------------------------------------------------------------------------

def _run_batched(session, cypher: str, items: list, key: str = "rows") -> None:
    for i in range(0, len(items), _BATCH):
        session.run(cypher, **{key: items[i : i + _BATCH]})


# ---------------------------------------------------------------------------
# Main populate routine
# ---------------------------------------------------------------------------

def populate(clear: bool = False) -> None:
    driver = get_driver()

    # Verify connectivity before doing anything
    try:
        driver.verify_connectivity()
    except Exception as exc:
        print(f"ERROR: Cannot reach Neo4j — {exc}")
        print("Set NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD in your .env file.")
        sys.exit(1)

    # ── 1. Schema ────────────────────────────────────────────────────────────
    create_schema(driver)

    # ── 2. Optionally wipe existing data ─────────────────────────────────────
    if clear:
        with driver.session() as s:
            s.run("MATCH (n) DETACH DELETE n")
        print("Cleared all existing graph data.")

    # ── 3. Sensors ───────────────────────────────────────────────────────────
    with driver.session() as s:
        s.run(
            """
            UNWIND $rows AS r
            MERGE (n:Sensor {id: r.id})
            SET n.name = r.name, n.unit = r.unit, n.description = r.description
            """,
            rows=SENSORS,
        )
    print(f"Upserted {len(SENSORS)} sensors.")

    # ── 4. Components ────────────────────────────────────────────────────────
    with driver.session() as s:
        s.run(
            """
            UNWIND $rows AS r
            MERGE (n:Component {id: r.id})
            SET n.name = r.name, n.subsystem = r.subsystem
            """,
            rows=COMPONENTS,
        )
    print(f"Upserted {len(COMPONENTS)} components.")

    # ── 5. Maintenance actions ───────────────────────────────────────────────
    with driver.session() as s:
        s.run(
            """
            UNWIND $rows AS r
            MERGE (n:MaintenanceAction {id: r.id})
            SET n.action_type = r.action_type, n.description = r.description
            """,
            rows=MAINTENANCE_ACTIONS,
        )
    print(f"Upserted {len(MAINTENANCE_ACTIONS)} maintenance actions.")

    # ── 6. Sensor → Component (MONITORS) ────────────────────────────────────
    monitors_pairs = [
        {"sensor_id": sid, "comp_id": cid}
        for sid, cid in SENSOR_COMPONENT_MAP.items()
    ]
    with driver.session() as s:
        s.run(
            """
            UNWIND $rows AS r
            MATCH (s:Sensor    {id: r.sensor_id})
            MATCH (c:Component {id: r.comp_id})
            MERGE (s)-[:MONITORS]->(c)
            """,
            rows=monitors_pairs,
        )
    print(f"Created {len(monitors_pairs)} MONITORS relationships.")

    # ── 7. Engines ───────────────────────────────────────────────────────────
    try:
        eng_df = _load_engines_pg()
        print(f"Loaded {len(eng_df)} engines from PostgreSQL.")
    except Exception as exc:
        print(f"PostgreSQL unavailable ({exc}); using mock engine data.")
        eng_df = _mock_engines()

    engine_rows = [
        {
            "id":      int(r["engine_id"]),
            "dataset": str(r["dataset"]),
            "rul":     int(r["rul"]) if pd.notna(r["rul"]) else -1,
            "status":  _status(float(r["rul"]) if pd.notna(r["rul"]) else 999),
        }
        for _, r in eng_df.iterrows()
    ]
    with driver.session() as s:
        _run_batched(s,
            """
            UNWIND $rows AS r
            MERGE (n:Engine {id: r.id})
            SET n.dataset = r.dataset, n.rul = r.rul, n.status = r.status
            """,
            engine_rows,
        )
    print(f"Upserted {len(engine_rows)} engines.")

    # ── 8. Engine → Sensor (HAS_SENSOR) ─────────────────────────────────────
    sensor_ids = [s["id"] for s in SENSORS]
    es_pairs = [
        {"eid": e["id"], "sid": sid}
        for e in engine_rows
        for sid in sensor_ids
    ]
    with driver.session() as s:
        _run_batched(s,
            """
            UNWIND $rows AS r
            MATCH (e:Engine {id: r.eid})
            MATCH (s:Sensor {id: r.sid})
            MERGE (e)-[:HAS_SENSOR]->(s)
            """,
            es_pairs,
        )
    print(f"Created {len(es_pairs)} HAS_SENSOR relationships.")

    # ── 9. Engine → Component (HAS_COMPONENT) ───────────────────────────────
    comp_ids = [c["id"] for c in COMPONENTS]
    ec_pairs = [
        {"eid": e["id"], "cid": cid}
        for e in engine_rows
        for cid in comp_ids
    ]
    with driver.session() as s:
        _run_batched(s,
            """
            UNWIND $rows AS r
            MATCH (e:Engine    {id: r.eid})
            MATCH (c:Component {id: r.cid})
            MERGE (e)-[:HAS_COMPONENT]->(c)
            """,
            ec_pairs,
        )
    print(f"Created {len(ec_pairs)} HAS_COMPONENT relationships.")

    # ── 10. Alerts ───────────────────────────────────────────────────────────
    try:
        alert_df = _load_alerts_pg()
        print(f"Loaded {len(alert_df)} alerts from PostgreSQL.")
    except Exception as exc:
        print(f"PostgreSQL unavailable ({exc}); using mock alert data.")
        alert_df = _mock_alerts(eng_df)

    engine_id_set = {r["id"] for r in engine_rows}
    alert_rows: list[dict] = []
    for _, r in alert_df.iterrows():
        eid = int(r["engine_id"])
        if eid not in engine_id_set:
            continue
        severity, rule_id = _classify(float(r["anomaly_score"]))
        alert_rows.append({
            "id":        f"alert_{eid}_{int(r['cycle'])}",
            "engine_id": eid,
            "rule_id":   rule_id,
            "severity":  severity,
            "cycle":     int(r["cycle"]),
            "comp_id":   RULE_COMPONENT_MAP[rule_id],
            "action_ids": SEVERITY_ACTIONS[severity],
        })

    if not alert_rows:
        print("No alerts to insert.")
    else:
        # Insert Alert nodes
        with driver.session() as s:
            _run_batched(s,
                """
                UNWIND $rows AS r
                MERGE (n:Alert {id: r.id})
                SET n.rule_id = r.rule_id, n.severity = r.severity, n.cycle = r.cycle
                """,
                [
                    {k: v for k, v in a.items()
                     if k not in ("engine_id", "comp_id", "action_ids")}
                    for a in alert_rows
                ],
            )
        print(f"Upserted {len(alert_rows)} alerts.")

        # Engine -[:TRIGGERED]-> Alert  and  Alert -[:AFFECTS]-> Component
        triggered_pairs = [
            {"eid": a["engine_id"], "aid": a["id"], "cid": a["comp_id"]}
            for a in alert_rows
        ]
        with driver.session() as s:
            _run_batched(s,
                """
                UNWIND $rows AS r
                MATCH (e:Engine    {id: r.eid})
                MATCH (a:Alert     {id: r.aid})
                MATCH (c:Component {id: r.cid})
                MERGE (e)-[:TRIGGERED]->(a)
                MERGE (a)-[:AFFECTS]->(c)
                """,
                triggered_pairs,
            )
        print(f"Created TRIGGERED + AFFECTS relationships ({len(triggered_pairs)}).")

        # Alert -[:REQUIRES]-> MaintenanceAction
        requires_pairs = [
            {"aid": a["id"], "mid": mid}
            for a in alert_rows
            for mid in a["action_ids"]
        ]
        with driver.session() as s:
            _run_batched(s,
                """
                UNWIND $rows AS r
                MATCH (a:Alert             {id: r.aid})
                MATCH (m:MaintenanceAction {id: r.mid})
                MERGE (a)-[:REQUIRES]->(m)
                """,
                requires_pairs,
            )
        print(f"Created {len(requires_pairs)} REQUIRES relationships.")

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n=== Graph population complete ===")
    print(f"  Sensors             : {len(SENSORS)}")
    print(f"  Components          : {len(COMPONENTS)}")
    print(f"  Maintenance actions : {len(MAINTENANCE_ACTIONS)}")
    print(f"  Engines             : {len(engine_rows)}")
    print(f"  Alerts              : {len(alert_rows)}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Populate the IntelliOps Neo4j graph")
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Delete all existing graph data before populating",
    )
    args = parser.parse_args()
    populate(clear=args.clear)
