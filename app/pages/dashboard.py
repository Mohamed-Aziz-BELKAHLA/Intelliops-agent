"""app/pages/dashboard.py — Fleet health dashboard."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Plotly dark theme defaults
# ---------------------------------------------------------------------------
_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#cbd5e1", size=12),
    margin=dict(l=10, r=10, t=36, b=10),
)


def _apply(fig: go.Figure) -> go.Figure:
    fig.update_layout(**_LAYOUT)
    fig.update_xaxes(gridcolor="#1e293b", zerolinecolor="#334155")
    fig.update_yaxes(gridcolor="#1e293b", zerolinecolor="#334155")
    return fig


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _load_data() -> tuple[pd.DataFrame, bool]:
    """Try to load from PostgreSQL; fall back to mock data."""
    try:
        from db.connection import get_engine
        from sqlalchemy import text

        engine = get_engine()
        with engine.connect() as conn:
            df = pd.read_sql(
                text(
                    """
                    SELECT DISTINCT ON (sr.engine_id)
                        sr.engine_id,
                        sr.cycle            AS last_cycle,
                        sr.rul,
                        sr.anomaly_score    AS avg_score,
                        sr.is_anomaly       AS any_anomaly,
                        e.dataset
                    FROM sensor_readings sr
                    JOIN engines e USING (engine_id)
                    ORDER BY
                        sr.engine_id,
                        ABS(sr.cycle::float - (
                            SELECT MAX(s2.cycle) * 0.6
                            FROM sensor_readings s2
                            WHERE s2.engine_id = sr.engine_id
                        ))
                    """
                ),
                conn,
            )
        return df, True
    except Exception:
        return _mock_data(), False


def _mock_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 100
    ruls = np.concatenate([
        rng.integers(0, 30, 12),
        rng.integers(30, 60, 18),
        rng.integers(60, 200, 70),
    ])
    rng.shuffle(ruls)
    scores = -0.05 * (1 - ruls / 200) + rng.normal(0, 0.03, n)
    datasets = rng.choice(["FD001", "FD002", "FD003", "FD004"], n)
    return pd.DataFrame({
        "engine_id":   np.arange(1, n + 1),
        "last_cycle":  rng.integers(50, 350, n),
        "rul":         ruls.clip(0),
        "avg_score":   scores,
        "any_anomaly": scores < -0.05,
        "dataset":     datasets,
    })


def _risk(rul: float) -> str:
    if rul < 30:
        return "CRITICAL"
    if rul < 60:
        return "WARNING"
    return "NORMAL"


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def render() -> None:
    st.markdown("## 📊 Fleet Health Dashboard")

    df, live = _load_data()
    if not live:
        st.info("🔌 PostgreSQL not connected — showing mock data", icon="ℹ️")

    # Rescale raw Isolation Forest scores (negative) to [0, 1] for display
    _s_min, _s_max = df["avg_score"].min(), df["avg_score"].max()
    if _s_max > _s_min:
        df["avg_score"] = (df["avg_score"] - _s_min) / (_s_max - _s_min)
    else:
        df["avg_score"] = 0.5

    df["risk"] = df["rul"].apply(_risk)
    n_crit = int((df["risk"] == "CRITICAL").sum())
    n_warn = int((df["risk"] == "WARNING").sum())
    n_norm = int((df["risk"] == "NORMAL").sum())
    n_anom = int(df["any_anomaly"].sum())
    avg_rul = float(df["rul"].mean())

    # ── KPIs ────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    kpis = [
        (c1, len(df),  "#38bdf8", "Total Engines"),
        (c2, n_crit,   "#f87171", "⚠ Critical"),
        (c3, n_warn,   "#fbbf24", "⚡ Warning"),
        (c4, n_norm,   "#34d399", "✓ Normal"),
        (c5, f"{avg_rul:.0f}", "#818cf8", "Avg RUL"),
        (c6, n_anom,   "#fb923c", "🔔 Alerts"),
    ]
    for col, val, color, label in kpis:
        with col:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-value" style="color:{color}">'
                f"{val}</div><div class='kpi-label'>{label}</div></div>",
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 1: Histogram + Donut ─────────────────────────────────────────
    col_hist, col_donut = st.columns([3, 2])

    with col_hist:
        st.markdown("#### RUL Distribution")
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=df["rul"], nbinsx=30,
            marker_color="#38bdf8", opacity=0.8,
            name="Engines",
        ))
        for x, color, label in [
            (30,  "#f87171", "Critical"),
            (70,  "#fbbf24", "Warning"),
            (100, "#34d399", "Advisory"),
        ]:
            fig.add_vline(
                x=x, line_dash="dash", line_color=color, line_width=1.5,
                annotation_text=label,
                annotation_font_color=color,
                annotation_position="top right",
            )
        fig.update_layout(
            **_LAYOUT,
            title=dict(text="", x=0),
            bargap=0.05,
            xaxis_title="Remaining Useful Life (cycles)",
            yaxis_title="Engine Count",
        )
        _apply(fig)
        st.plotly_chart(fig, use_container_width=True)

    with col_donut:
        st.markdown("#### Fleet Health")
        fig2 = go.Figure(go.Pie(
            labels=["CRITICAL", "WARNING", "NORMAL"],
            values=[n_crit, n_warn, n_norm],
            hole=0.62,
            marker_colors=["#ef4444", "#f59e0b", "#22c55e"],
            textinfo="percent+label",
            textfont_color="#cbd5e1",
        ))
        fig2.update_layout(
            **_LAYOUT,
            showlegend=False,
            annotations=[dict(
                text=f"<b>{len(df)}</b><br>engines",
                font_size=14, font_color="#cbd5e1",
                showarrow=False,
            )],
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Row 2: Scatter ───────────────────────────────────────────────────
    st.markdown("#### RUL vs Anomaly Score")
    color_map = {"CRITICAL": "#ef4444", "WARNING": "#f59e0b", "NORMAL": "#22c55e"}
    fig3 = px.scatter(
        df, x="rul", y="avg_score",
        color="risk",
        color_discrete_map=color_map,
        hover_data=["engine_id", "dataset"],
        labels={"rul": "Predicted RUL (cycles)", "avg_score": "Anomaly Score (0–1)"},
    )
    fig3.add_vline(x=30, line_dash="dash", line_color="#ef4444", line_width=1)
    fig3.add_vline(x=60, line_dash="dash", line_color="#f59e0b", line_width=1)
    _apply(fig3)
    st.plotly_chart(fig3, use_container_width=True)

    # ── Row 3: Alerts table ──────────────────────────────────────────────
    st.markdown("#### 🔔 Active Alerts")
    alerts = df[df["risk"].isin(["CRITICAL", "WARNING"])].copy()
    alerts = alerts.sort_values(["risk", "rul"])

    def _badge(r: str) -> str:
        cls = "badge-critical" if r == "CRITICAL" else "badge-warning"
        return f'<span class="badge {cls}">{r}</span>'

    if alerts.empty:
        st.success("No active alerts — all engines nominal.")
    else:
        html_rows = ""
        for _, row in alerts.head(20).iterrows():
            b = _badge(row["risk"])
            html_rows += (
                f"<tr>"
                f"<td style='padding:6px 10px'>Engine {int(row['engine_id'])}</td>"
                f"<td style='padding:6px 10px'>{b}</td>"
                f"<td style='padding:6px 10px'>{int(row['rul'])} cycles</td>"
                f"<td style='padding:6px 10px'>{row['avg_score']:.3f}</td>"
                f"<td style='padding:6px 10px'>{row['dataset']}</td>"
                f"</tr>"
            )
        st.markdown(
            f"""<div style="overflow-x:auto">
            <table style="width:100%;border-collapse:collapse;font-size:0.85rem">
            <thead><tr style="color:#64748b;border-bottom:1px solid #334155">
              <th style="padding:6px 10px;text-align:left">Engine</th>
              <th style="padding:6px 10px;text-align:left">Risk</th>
              <th style="padding:6px 10px;text-align:left">RUL</th>
              <th style="padding:6px 10px;text-align:left">Anomaly Score</th>
              <th style="padding:6px 10px;text-align:left">Dataset</th>
            </tr></thead>
            <tbody>{html_rows}</tbody>
            </table></div>""",
            unsafe_allow_html=True,
        )

    # ── Row 4: Full engine table ─────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("🗂️ All Engines")
    fc1, fc2 = st.columns(2)
    with fc1:
        risk_filter = st.multiselect(
            "Filter by risk",
            ["CRITICAL", "WARNING", "NORMAL"],
            default=["CRITICAL", "WARNING", "NORMAL"],
        )
    with fc2:
        ds_filter = st.multiselect(
            "Filter by dataset",
            sorted(df["dataset"].unique()),
            default=sorted(df["dataset"].unique()),
        )

    filtered = df[df["risk"].isin(risk_filter) & df["dataset"].isin(ds_filter)].copy()
    filtered = filtered.sort_values("rul").reset_index(drop=True)
    display_cols = ["engine_id", "dataset", "risk", "rul", "avg_score", "last_cycle", "any_anomaly"]
    st.dataframe(
        filtered[display_cols].rename(columns={
            "engine_id": "Engine ID",
            "dataset": "Dataset",
            "risk": "Risk Level",
            "rul": "RUL (cycles)",
            "avg_score": "Anomaly Score",
            "last_cycle": "Last Cycle",
            "any_anomaly": "Anomalous",
        }),
        use_container_width=True,
        height=320,
    )
