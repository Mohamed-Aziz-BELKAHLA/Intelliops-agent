"""app/pages/engine_details.py — Per-engine RUL trend, anomaly timeline, sensor subplots."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ---------------------------------------------------------------------------
# Dark chart helpers
# ---------------------------------------------------------------------------

_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#cbd5e1", size=11),
    margin=dict(l=10, r=10, t=40, b=10),
)


def _apply(fig: go.Figure) -> go.Figure:
    fig.update_layout(**_LAYOUT)
    fig.update_xaxes(gridcolor="#1e293b", zerolinecolor="#334155")
    fig.update_yaxes(gridcolor="#1e293b", zerolinecolor="#334155")
    return fig


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

ACTIVE_SENSORS = [
    "sensor_2", "sensor_3", "sensor_4", "sensor_5", "sensor_6",
    "sensor_7", "sensor_8", "sensor_9", "sensor_11", "sensor_12",
    "sensor_13", "sensor_14", "sensor_15", "sensor_16", "sensor_17",
    "sensor_20", "sensor_21",
]

SENSOR_LABELS = {
    "sensor_2":  "Fan Inlet Temp (T2)",
    "sensor_3":  "LPC Outlet Temp (T24)",
    "sensor_4":  "HPC Outlet Temp (T30)",
    "sensor_7":  "Bypass Duct Pressure (P15)",
    "sensor_9":  "Fan Speed (Nf)",
    "sensor_11": "Core Speed (Nc)",
    "sensor_12": "Engine Pressure Ratio",
    "sensor_14": "Fuel Flow Ratio (φ)",
}

DEFAULT_SENSORS = list(SENSOR_LABELS.keys())


def _load_engine_data(engine_id: int) -> tuple[pd.DataFrame, bool]:
    try:
        from db.connection import get_engine as get_db_engine
        from sqlalchemy import text

        cols = ", ".join(ACTIVE_SENSORS)
        db = get_db_engine()
        with db.connect() as conn:
            df = pd.read_sql(
                text(
                    f"SELECT cycle, rul, is_anomaly, anomaly_score, {cols} "
                    f"FROM sensor_readings "
                    f"WHERE engine_id = :eid "
                    f"ORDER BY cycle"
                ),
                conn,
                params={"eid": engine_id},
            )
        return df, True
    except Exception:
        return _mock_engine(engine_id), False


def _mock_engine(engine_id: int) -> pd.DataFrame:
    rng = np.random.default_rng(engine_id)
    n = rng.integers(150, 300)
    cycles = np.arange(1, n + 1)
    rul = np.maximum(0, (n - cycles) + rng.normal(0, 3, n)).astype(int)
    t = cycles / n
    score = -0.02 - 0.18 * t ** 2 + rng.normal(0, 0.02, n)
    is_anom = score < -0.08

    data: dict = {
        "cycle": cycles,
        "rul": rul,
        "anomaly_score": score,
        "is_anomaly": is_anom,
    }
    baselines = {
        "sensor_2": 490, "sensor_3": 605, "sensor_4": 1260, "sensor_5": 1110,
        "sensor_6": 9.0, "sensor_7": 16.5, "sensor_8": 195, "sensor_9": 2150,
        "sensor_11": 9900, "sensor_12": 1.27, "sensor_13": 167, "sensor_14": 0.052,
        "sensor_15": 2280, "sensor_16": 10060, "sensor_17": 5.5,
        "sensor_20": 0.97, "sensor_21": 8.6,
    }
    for s, base in baselines.items():
        drift = rng.normal(0, base * 0.005, n).cumsum() * (1 + t * 0.3)
        data[s] = base + drift + rng.normal(0, base * 0.003, n)

    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------

def _rul_chart(df: pd.DataFrame) -> go.Figure:
    cycles = df["cycle"].values
    rul = df["rul"].values.astype(float)

    # 90 % CI band via rolling std
    window = max(5, len(df) // 20)
    series = pd.Series(rul)
    std = series.rolling(window, min_periods=1).std().fillna(0).values
    upper = rul + 1.645 * std
    lower = np.maximum(0, rul - 1.645 * std)

    fig = go.Figure()
    # CI band
    fig.add_trace(go.Scatter(
        x=np.concatenate([cycles, cycles[::-1]]),
        y=np.concatenate([upper, lower[::-1]]),
        fill="toself",
        fillcolor="rgba(56,189,248,0.12)",
        line=dict(color="rgba(0,0,0,0)"),
        hoverinfo="skip",
        name="90% CI",
    ))
    # RUL line
    fig.add_trace(go.Scatter(
        x=cycles, y=rul,
        line=dict(color="#38bdf8", width=2),
        name="RUL",
    ))
    # Threshold lines
    for y, color, label in [(30, "#ef4444", "Critical"), (60, "#f59e0b", "Warning")]:
        fig.add_hline(y=y, line_dash="dash", line_color=color, line_width=1.2,
                      annotation_text=label, annotation_font_color=color,
                      annotation_position="right")

    fig.update_layout(
        **_LAYOUT,
        title="RUL Trend with 90% Confidence Band",
        xaxis_title="Cycle",
        yaxis_title="RUL (cycles)",
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return _apply(fig)


def _anomaly_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    normal_mask = ~df["is_anomaly"]
    anom_mask = df["is_anomaly"]

    fig.add_trace(go.Scatter(
        x=df.loc[normal_mask, "cycle"],
        y=df.loc[normal_mask, "anomaly_score"],
        mode="lines+markers",
        marker=dict(color="#38bdf8", size=3),
        line=dict(color="#38bdf8", width=1),
        name="Normal",
    ))
    if anom_mask.any():
        fig.add_trace(go.Scatter(
            x=df.loc[anom_mask, "cycle"],
            y=df.loc[anom_mask, "anomaly_score"],
            mode="markers",
            marker=dict(color="#ef4444", size=6, symbol="circle"),
            name="Anomaly",
        ))

    fig.update_layout(
        **_LAYOUT,
        title="Anomaly Score Timeline",
        xaxis_title="Cycle",
        yaxis_title="Anomaly Score (0–1)",
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return _apply(fig)


def _sensor_subplots(df: pd.DataFrame, selected: list[str]) -> go.Figure:
    n = len(selected)
    if n == 0:
        return go.Figure()
    cols = min(2, n)
    rows = (n + cols - 1) // cols
    fig = make_subplots(
        rows=rows, cols=cols,
        subplot_titles=[SENSOR_LABELS.get(s, s) for s in selected],
        vertical_spacing=0.10,
        horizontal_spacing=0.08,
    )
    colors = ["#38bdf8", "#818cf8", "#34d399", "#fb923c",
              "#f472b6", "#fbbf24", "#a78bfa", "#67e8f9"]
    for idx, sensor in enumerate(selected):
        r, c = divmod(idx, cols)
        fig.add_trace(
            go.Scatter(
                x=df["cycle"],
                y=df[sensor],
                mode="lines",
                line=dict(color=colors[idx % len(colors)], width=1.5),
                name=SENSOR_LABELS.get(sensor, sensor),
                showlegend=False,
            ),
            row=r + 1, col=c + 1,
        )
    fig.update_layout(
        **_LAYOUT,
        height=200 * rows,
        title="Sensor History",
    )
    # style every axis
    for i in range(1, rows * cols + 1):
        fig.update_xaxes(gridcolor="#1e293b", row=(i - 1) // cols + 1, col=(i - 1) % cols + 1)
        fig.update_yaxes(gridcolor="#1e293b", row=(i - 1) // cols + 1, col=(i - 1) % cols + 1)
    # subplot titles colour
    for ann in fig.layout.annotations:
        ann.font.color = "#94a3b8"
        ann.font.size = 11
    return fig


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def render() -> None:
    st.markdown("## 🔍 Engine Details")

    # ── Engine selector ──────────────────────────────────────────────────
    col_sel, col_info = st.columns([1, 3])
    with col_sel:
        engine_id = st.selectbox(
            "Select Engine",
            options=list(range(1, 101)),
            format_func=lambda x: f"Engine {x:03d}",
        )

    df, live = _load_engine_data(engine_id)
    if not live:
        col_info.info("🔌 PostgreSQL not connected — showing mock data", icon="ℹ️")

    # Rescale raw Isolation Forest scores (negative) to [0, 1] for display
    _s_min, _s_max = df["anomaly_score"].min(), df["anomaly_score"].max()
    if _s_max > _s_min:
        df["anomaly_score"] = (df["anomaly_score"] - _s_min) / (_s_max - _s_min)
    else:
        df["anomaly_score"] = 0.5

    if df.empty:
        st.warning(f"No data found for engine {engine_id}.")
        return

    latest = df.iloc[-1]
    rul_val = int(latest["rul"]) if pd.notna(latest["rul"]) else "N/A"
    score_val = float(latest["anomaly_score"])
    risk = "CRITICAL" if isinstance(rul_val, int) and rul_val < 30 else (
        "WARNING" if isinstance(rul_val, int) and rul_val < 60 else "NORMAL"
    )
    risk_color = {"CRITICAL": "#f87171", "WARNING": "#fbbf24", "NORMAL": "#34d399"}[risk]
    anom_flag = bool(latest["is_anomaly"])

    # KPI strip
    k1, k2, k3, k4, k5 = st.columns(5)
    kpis_eng = [
        (k1, f"Engine {engine_id}", "#38bdf8", "Engine ID"),
        (k2, f"{int(latest['cycle'])}", "#818cf8", "Last Cycle"),
        (k3, rul_val, risk_color, "RUL (cycles)"),
        (k4, f"{score_val:.3f}", "#fb923c", "Anomaly Score"),
        (k5, risk, risk_color, "Risk Level"),
    ]
    for col, val, color, label in kpis_eng:
        with col:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-value" style="color:{color};font-size:1.4rem">'
                f"{val}</div><div class='kpi-label'>{label}</div></div>",
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Anomaly counts ────────────────────────────────────────────────────
    total = len(df)
    n_anom = int(df["is_anomaly"].sum())
    pct = 100 * n_anom / total if total else 0
    anom_color = "#ef4444" if pct > 10 else "#f59e0b" if pct > 5 else "#34d399"
    st.markdown(
        f'<p style="color:#94a3b8;font-size:0.85rem">'
        f'<b style="color:{anom_color}">{n_anom}</b> anomalous cycles out of '
        f'<b style="color:#cbd5e1">{total}</b> total '
        f'(<b style="color:{anom_color}">{pct:.1f}%</b>) · '
        f'Latest cycle: <span class="badge {"badge-critical" if anom_flag else "badge-normal"}">'
        f'{"ANOMALY" if anom_flag else "NORMAL"}</span></p>',
        unsafe_allow_html=True,
    )

    # ── RUL trend ─────────────────────────────────────────────────────────
    st.plotly_chart(_rul_chart(df), use_container_width=True)

    # ── Anomaly timeline ──────────────────────────────────────────────────
    st.plotly_chart(_anomaly_chart(df), use_container_width=True)

    # ── Sensor subplots ───────────────────────────────────────────────────
    st.markdown("#### 📡 Sensor History")
    available = [s for s in DEFAULT_SENSORS if s in df.columns]
    selected = st.multiselect(
        "Select sensors to display",
        options=available,
        default=available,
        format_func=lambda s: SENSOR_LABELS.get(s, s),
    )
    if selected:
        st.plotly_chart(_sensor_subplots(df, selected), use_container_width=True)
    else:
        st.info("Select at least one sensor above.")
