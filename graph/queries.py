"""graph/queries.py — Read-only query functions for the Neo4j knowledge graph.

All functions return a formatted string suitable for direct agent output.
They raise no exceptions — Neo4j errors are caught and returned as messages.
"""

from graph.neo4j_connection import get_driver


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _session():
    return get_driver().session()


# ---------------------------------------------------------------------------
# 1. Engine neighbours — sensors, components, and recent alerts
# ---------------------------------------------------------------------------

def get_engine_neighbors(engine_id: int) -> str:
    """Return a topology summary for one engine: sensors, components, alerts."""
    try:
        with _session() as s:
            # Single query using WITH-chaining to avoid cartesian product
            rec = s.run(
                """
                MATCH (e:Engine {id: $eid})
                OPTIONAL MATCH (e)-[:HAS_SENSOR]->(sen:Sensor)
                WITH e, collect(sen {.id, .name, .unit}) AS sensors
                OPTIONAL MATCH (e)-[:HAS_COMPONENT]->(c:Component)
                WITH e, sensors, collect(c {.id, .name, .subsystem}) AS components
                OPTIONAL MATCH (e)-[:TRIGGERED]->(a:Alert)
                WITH e, sensors, components,
                     collect(a {.id, .severity, .rule_id, .cycle}) AS alerts
                RETURN e {.id, .dataset, .rul, .status} AS engine,
                       sensors, components, alerts
                """,
                eid=engine_id,
            ).single()

        if rec is None:
            return (
                f"Engine {engine_id} not found in the knowledge graph. "
                "Run `python graph/populate_graph.py` to populate."
            )

        eng      = rec["engine"]
        sensors  = rec["sensors"]
        comps    = rec["components"]
        alerts   = sorted(rec["alerts"], key=lambda a: a.get("cycle", 0), reverse=True)

        lines = [
            f"=== Engine {engine_id} — Knowledge Graph Topology ===",
            f"Dataset : {eng['dataset']}  |  RUL : {eng['rul']} cycles  |  Status : {eng['status']}",
            "",
            f"Monitored Sensors ({len(sensors)}):",
        ]
        for s in sensors[:7]:
            lines.append(f"  • {s['id']:12s}  {s['name']}  [{s['unit']}]")
        if len(sensors) > 7:
            lines.append(f"  … and {len(sensors) - 7} more sensors")

        lines.append(f"\nConnected Components ({len(comps)}):")
        for c in comps:
            lines.append(f"  • {c['name']:12s}  ({c['subsystem']})")

        lines.append(f"\nTriggered Alerts ({len(alerts)} total, showing latest 5):")
        if alerts:
            for a in alerts[:5]:
                lines.append(
                    f"  • Cycle {a.get('cycle', '?'):>4}  [{a.get('severity', '?'):8s}]  "
                    f"Rule: {a.get('rule_id', '?')}"
                )
        else:
            lines.append("  No alerts recorded for this engine.")

        return "\n".join(lines)

    except Exception as exc:
        return f"Knowledge graph unavailable: {exc}"


# ---------------------------------------------------------------------------
# 2. Critical engines — all with RUL < 30
# ---------------------------------------------------------------------------

def get_critical_engines_graph() -> str:
    """Return all engines with RUL < 30 and their alert counts."""
    try:
        with _session() as s:
            records = s.run(
                """
                MATCH (e:Engine)
                WHERE e.rul >= 0 AND e.rul < 30
                OPTIONAL MATCH (e)-[:TRIGGERED]->(a:Alert)
                WITH e, count(a) AS alert_count
                RETURN e.id      AS engine_id,
                       e.dataset AS dataset,
                       e.rul     AS rul,
                       e.status  AS status,
                       alert_count
                ORDER BY e.rul ASC
                LIMIT 25
                """,
            ).data()

        if not records:
            return "No CRITICAL engines (RUL < 30) found in the knowledge graph."

        lines = [
            f"=== Critical Engines (RUL < 30) — {len(records)} found ===",
            f"{'Engine':>8}  {'Dataset':>7}  {'RUL':>5}  {'Alerts':>6}  Status",
            "─" * 44,
        ]
        for r in records:
            lines.append(
                f"  {r['engine_id']:>5}    {r['dataset']:>6}   {r['rul']:>4}   "
                f"{r['alert_count']:>5}  {r['status']}"
            )
        return "\n".join(lines)

    except Exception as exc:
        return f"Knowledge graph unavailable: {exc}"


# ---------------------------------------------------------------------------
# 3. Component risk map — which components accumulate the most alerts
# ---------------------------------------------------------------------------

def get_component_risk_map() -> str:
    """Return components ranked by total alert count across the fleet."""
    try:
        with _session() as s:
            records = s.run(
                """
                MATCH (e:Engine)-[:TRIGGERED]->(a:Alert)-[:AFFECTS]->(c:Component)
                RETURN c.name       AS component,
                       c.subsystem  AS subsystem,
                       count(a)            AS alert_count,
                       count(DISTINCT e.id) AS affected_engines,
                       collect(DISTINCT a.severity) AS severities
                ORDER BY alert_count DESC
                """,
            ).data()

        if not records:
            return (
                "No component risk data found. "
                "Run `python graph/populate_graph.py` to populate alerts."
            )

        lines = [
            "=== Component Risk Map (fleet-wide) ===",
            f"{'Component':>12}  {'Subsystem':>12}  {'Alerts':>7}  {'Engines':>7}  Severities",
            "─" * 64,
        ]
        for r in records:
            sevs = ", ".join(sorted(set(r["severities"])))
            lines.append(
                f"  {r['component']:>10}  {r['subsystem']:>12}   "
                f"{r['alert_count']:>5}   {r['affected_engines']:>5}  {sevs}"
            )
        return "\n".join(lines)

    except Exception as exc:
        return f"Knowledge graph unavailable: {exc}"


# ---------------------------------------------------------------------------
# 4. Similar engines — same dataset, RUL within ±30 cycles
# ---------------------------------------------------------------------------

def find_similar_engines(engine_id: int) -> str:
    """Find engines in the same dataset with similar RUL to the target."""
    try:
        with _session() as s:
            # First fetch target engine info
            target = s.run(
                "MATCH (e:Engine {id: $eid}) RETURN e {.id, .dataset, .rul, .status} AS e",
                eid=engine_id,
            ).single()

            if target is None:
                return (
                    f"Engine {engine_id} not found in the knowledge graph. "
                    "Run `python graph/populate_graph.py` to populate."
                )

            eng = target["e"]

            records = s.run(
                """
                MATCH (e:Engine {id: $eid})
                MATCH (other:Engine)
                WHERE other.id <> $eid
                  AND other.dataset = e.dataset
                  AND abs(toFloat(coalesce(other.rul, 0)) - toFloat(coalesce(e.rul, 0))) <= 30
                WITH other,
                     abs(toFloat(coalesce(other.rul, 0)) - toFloat(coalesce(e.rul, 0))) AS rul_diff
                OPTIONAL MATCH (other)-[:TRIGGERED]->(a:Alert)
                RETURN other.id      AS engine_id,
                       other.dataset AS dataset,
                       other.rul     AS rul,
                       other.status  AS status,
                       rul_diff,
                       count(a)      AS alert_count
                ORDER BY rul_diff ASC, alert_count DESC
                LIMIT 5
                """,
                eid=engine_id,
            ).data()

        lines = [
            f"=== Engines Similar to Engine {engine_id} ===",
            f"Target  →  Dataset: {eng['dataset']}  |  RUL: {eng['rul']}  |  Status: {eng['status']}",
            "",
        ]
        if not records:
            lines.append(
                f"No engines found in dataset {eng['dataset']} with RUL within ±30 of {eng['rul']}."
            )
        else:
            lines.append(
                f"{'Engine':>8}  {'Dataset':>7}  {'RUL':>5}  {'ΔRUL':>5}  "
                f"{'Alerts':>6}  Status"
            )
            lines.append("─" * 50)
            for r in records:
                lines.append(
                    f"  {r['engine_id']:>5}    {r['dataset']:>6}  "
                    f"{r['rul']:>5}  {int(r['rul_diff']):>5}  "
                    f"{r['alert_count']:>5}  {r['status']}"
                )

        return "\n".join(lines)

    except Exception as exc:
        return f"Knowledge graph unavailable: {exc}"
