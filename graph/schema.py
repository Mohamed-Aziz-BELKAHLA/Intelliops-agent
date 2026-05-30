"""graph/schema.py — Static domain data and Neo4j schema constraints.

Node labels:    Engine, Sensor, Component, Alert, MaintenanceAction
Relationships:  HAS_SENSOR, HAS_COMPONENT, MONITORS, TRIGGERED, AFFECTS, REQUIRES
"""

# ---------------------------------------------------------------------------
# Static sensor catalogue (14 informative sensors from CMAPSS)
# ---------------------------------------------------------------------------

SENSORS: list[dict] = [
    {
        "id": "sensor_2",
        "name": "Fan Inlet Temp (T2)",
        "unit": "°R",
        "description": "Reflects ambient/inlet conditions; elevation indicates inlet icing",
    },
    {
        "id": "sensor_3",
        "name": "LPC Outlet Temp (T24)",
        "unit": "°R",
        "description": "Compressor efficiency; rising trend indicates degradation",
    },
    {
        "id": "sensor_4",
        "name": "HPC Outlet Temp (T30)",
        "unit": "°R",
        "description": "Most sensitive degradation indicator; >15°R above rolling mean warrants escalation",
    },
    {
        "id": "sensor_7",
        "name": "Bypass Duct Static Press (P15)",
        "unit": "psia",
        "description": "Deviation indicates bypass duct leakage or nacelle damage",
    },
    {
        "id": "sensor_8",
        "name": "HPC Outlet Pressure (P30)",
        "unit": "psia",
        "description": "Core health; falling at constant throttle indicates HPC fouling or erosion",
    },
    {
        "id": "sensor_9",
        "name": "Fan Speed (Nf)",
        "unit": "rpm",
        "description": "Fan blade and N1 bearing health; most common anomaly precursor",
    },
    {
        "id": "sensor_11",
        "name": "Core Speed (Nc)",
        "unit": "rpm",
        "description": "HPC degradation indicator; slow decline = fouling; rapid variation = surge/stall",
    },
    {
        "id": "sensor_12",
        "name": "Engine Pressure Ratio (EPR)",
        "unit": "dimensionless",
        "description": "Primary thrust-setting indicator; declining EPR = net thrust reduction",
    },
    {
        "id": "sensor_13",
        "name": "HPC Outlet Static Press (Ps30)",
        "unit": "psia",
        "description": "Used with sensor_8 for HPC Mach number calculation and combustor monitoring",
    },
    {
        "id": "sensor_14",
        "name": "Fuel Flow Ratio (phi)",
        "unit": "pps/psi",
        "description": "Combustion efficiency; increasing at constant thrust = combustor degradation; strong RUL predictor",
    },
    {
        "id": "sensor_15",
        "name": "Corrected Fan Speed (NRf)",
        "unit": "rpm",
        "description": "Fan speed corrected to standard day conditions; removes ambient effect",
    },
    {
        "id": "sensor_17",
        "name": "Bypass Ratio (BPR)",
        "unit": "dimensionless",
        "description": "Declining BPR = increasing core airflow demand; may indicate HPT nozzle blockage",
    },
    {
        "id": "sensor_20",
        "name": "Bleed Enthalpy (htBleed)",
        "unit": "BTU/lbm",
        "description": "Bleed air quality; elevated value increases turbine inlet temp and life consumption",
    },
    {
        "id": "sensor_21",
        "name": "Bleed Air Flow (W31)",
        "unit": "lbm/s",
        "description": "High bleed demand loads engine thermally; anomalous trends indicate scheduling issues",
    },
]

# ---------------------------------------------------------------------------
# Static component catalogue (7 major turbofan subsystems)
# ---------------------------------------------------------------------------

COMPONENTS: list[dict] = [
    {"id": "comp_fan",       "name": "Fan",       "subsystem": "cold_section"},
    {"id": "comp_lpc",       "name": "LPC",       "subsystem": "cold_section"},
    {"id": "comp_hpc",       "name": "HPC",       "subsystem": "cold_section"},
    {"id": "comp_combustor", "name": "Combustor", "subsystem": "hot_section"},
    {"id": "comp_hpt",       "name": "HPT",       "subsystem": "hot_section"},
    {"id": "comp_lpt",       "name": "LPT",       "subsystem": "hot_section"},
    {"id": "comp_accessory", "name": "Accessory", "subsystem": "accessory"},
]

# Sensor → Component mapping (based on sensor_guide.txt diagnostic groups)
SENSOR_COMPONENT_MAP: dict[str, str] = {
    "sensor_2":  "comp_fan",        # Fan Inlet Temp — fan inlet system
    "sensor_3":  "comp_lpc",        # LPC Outlet Temp — LPC
    "sensor_4":  "comp_hpc",        # HPC Outlet Temp — HPC (most sensitive)
    "sensor_7":  "comp_fan",        # Bypass Duct Pressure — fan bypass
    "sensor_8":  "comp_hpc",        # HPC Outlet Pressure — HPC core health
    "sensor_9":  "comp_fan",        # Fan Speed — fan spool / N1 bearing
    "sensor_11": "comp_hpc",        # Core Speed — HPC degradation
    "sensor_12": "comp_fan",        # EPR — fan thrust output
    "sensor_13": "comp_hpc",        # HPC Outlet Static Press — HPC Mach
    "sensor_14": "comp_combustor",  # Fuel Flow Ratio — combustion health
    "sensor_15": "comp_fan",        # Corrected Fan Speed — fan dynamics
    "sensor_17": "comp_hpt",        # Bypass Ratio — HPT nozzle indicator
    "sensor_20": "comp_accessory",  # Bleed Enthalpy — bleed air system
    "sensor_21": "comp_accessory",  # Bleed Air Flow — bleed scheduling
}

# ---------------------------------------------------------------------------
# Maintenance action catalogue
# ---------------------------------------------------------------------------

MAINTENANCE_ACTIONS: list[dict] = [
    {
        "id": "action_immediate_inspect",
        "action_type": "Inspection",
        "description": "Immediate borescope inspection of affected component required",
    },
    {
        "id": "action_schedule_inspect",
        "action_type": "Inspection",
        "description": "Schedule preventive inspection within next 50 cycles",
    },
    {
        "id": "action_replace",
        "action_type": "Replacement",
        "description": "Emergency component replacement required before next flight",
    },
    {
        "id": "action_monitor",
        "action_type": "Monitoring",
        "description": "Increase monitoring frequency; log sensor readings every cycle",
    },
    {
        "id": "action_recalibrate",
        "action_type": "Calibration",
        "description": "Sensor recalibration and cross-validation with redundant systems",
    },
    {
        "id": "action_overhaul",
        "action_type": "Overhaul",
        "description": "Full engine overhaul required; ground engine immediately",
    },
]

# Alert severity → required maintenance actions
SEVERITY_ACTIONS: dict[str, list[str]] = {
    "CRITICAL": ["action_immediate_inspect", "action_replace"],
    "WARNING":  ["action_schedule_inspect", "action_monitor"],
    "INFO":     ["action_monitor", "action_recalibrate"],
}

# Alert rule → component most likely affected (drives AFFECTS relationship)
RULE_COMPONENT_MAP: dict[str, str] = {
    "RULE-SEVERE-001": "comp_hpc",        # Severe anomaly → HPC (most critical subsystem)
    "RULE-WARN-002":   "comp_fan",        # Warning → Fan (most common anomaly precursor)
    "RULE-INFO-003":   "comp_accessory",  # Info → Accessory (bleed/secondary systems)
}

# ---------------------------------------------------------------------------
# Uniqueness constraints (Neo4j 4.x / 5.x / AuraDB syntax)
# ---------------------------------------------------------------------------

CONSTRAINTS: list[str] = [
    "CREATE CONSTRAINT engine_id IF NOT EXISTS FOR (n:Engine) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT sensor_id IF NOT EXISTS FOR (n:Sensor) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT component_id IF NOT EXISTS FOR (n:Component) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT alert_id IF NOT EXISTS FOR (n:Alert) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT action_id IF NOT EXISTS FOR (n:MaintenanceAction) REQUIRE n.id IS UNIQUE",
]


def create_schema(driver) -> None:
    """Apply uniqueness constraints to the Neo4j instance."""
    with driver.session() as session:
        for cypher in CONSTRAINTS:
            session.run(cypher)
    print(f"Schema: {len(CONSTRAINTS)} constraints applied.")
