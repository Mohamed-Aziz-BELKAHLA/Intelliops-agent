"""app/pages/home.py — Home / landing page."""

import streamlit as st


def render() -> None:
    # ── Hero ──────────────────────────────────────────────────────────────
    st.markdown(
        """
        <div style="text-align:center;padding:2.5rem 0 1.5rem">
            <div style="font-size:3.5rem;margin-bottom:0.5rem">⚙️</div>
            <h1 style="font-size:2.6rem;font-weight:800;
                       background:linear-gradient(90deg,#38bdf8,#818cf8);
                       -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                       margin:0">IntelliOps Agent</h1>
            <p style="color:#94a3b8;font-size:1.05rem;margin-top:0.6rem">
                AI-Powered Predictive Maintenance for Turbofan Engines
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    for col, icon, label, val in [
        (col1, "🛩️", "Engines Monitored", "100"),
        (col2, "🤖", "ML Models", "3"),
        (col3, "📄", "Knowledge Docs", "6"),
    ]:
        with col:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-value" style="color:#38bdf8">'
                f"{val}</div><div class='kpi-label'>{icon} {label}</div></div>",
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Architecture cards ────────────────────────────────────────────────
    st.markdown("### 🏗️ System Architecture")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            """
            <div class="card">
                <h4 style="color:#38bdf8;margin-top:0">🤖 AI Layer</h4>
                <ul style="color:#94a3b8;padding-left:1.2rem;margin:0;font-size:0.88rem">
                    <li>LangGraph ReAct Orchestrator</li>
                    <li>Groq LLM (llama-3.3-70b)</li>
                    <li>5 LangChain Tools</li>
                    <li>RAG Pipeline (Qdrant)</li>
                    <li>Conversation Memory</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="card">
                <h4 style="color:#818cf8;margin-top:0">🧠 ML Models</h4>
                <ul style="color:#94a3b8;padding-left:1.2rem;margin:0;font-size:0.88rem">
                    <li>Isolation Forest (Anomaly)</li>
                    <li>Random Forest (RUL)</li>
                    <li>XGBoost (RUL backup)</li>
                    <li>StandardScaler features</li>
                    <li>MLflow experiment tracking</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        st.markdown(
            """
            <div class="card">
                <h4 style="color:#34d399;margin-top:0">🗄️ Data Layer</h4>
                <ul style="color:#94a3b8;padding-left:1.2rem;margin:0;font-size:0.88rem">
                    <li>PostgreSQL (sensor readings)</li>
                    <li>NASA CMAPSS dataset</li>
                    <li>17 active sensors / engine</li>
                    <li>FD001 – FD004 datasets</li>
                    <li>SQLAlchemy ORM</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Tools list ────────────────────────────────────────────────────────
    st.markdown("### 🛠️ Agent Tools")

    tools = [
        ("#38bdf8", "query_database",       "Natural language → SQL → PostgreSQL. Ask anything about the fleet data."),
        ("#818cf8", "detect_anomalies",      "Isolation Forest scoring on all cycles for a given engine_id."),
        ("#34d399", "predict_rul",           "Random Forest RUL prediction with CRITICAL / WARNING / NORMAL risk level."),
        ("#fb923c", "get_system_summary",    "Fleet-wide health snapshot: anomaly rates, avg RUL, risk breakdown."),
        ("#f472b6", "search_documentation",  "Semantic RAG search over 6 technical knowledge-base documents."),
    ]

    for color, name, desc in tools:
        st.markdown(
            f"""
            <div class="card" style="border-left:3px solid {color};padding-left:1rem">
                <span style="color:{color};font-family:monospace;font-weight:700">{name}</span>
                <span style="color:#94a3b8;font-size:0.85rem;margin-left:0.75rem">{desc}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Roadmap ───────────────────────────────────────────────────────────
    st.markdown("### 🗺️ Project Roadmap")

    weeks = [
        (1,  "Data Pipeline",      "NASA CMAPSS ingestion → PostgreSQL"),
        (2,  "ML Models",          "Isolation Forest + Random Forest + XGBoost + MLflow"),
        (3,  "Agent Tools",        "5 LangChain tools + db/queries.py QueryRunner"),
        (4,  "Orchestrator",       "LangGraph ReAct loop + RAG pipeline (Qdrant)"),
        (5,  "UI / Streamlit",     "Dashboard, Chat Agent, Engine Details pages"),
        (6,  "Knowledge Graph",    "Neo4j engine topology, component risk map, similarity search"),
        (7,  "REST API",           "9 FastAPI endpoints across engines, fleet, agent, graph routers"),
        (8,  "Docker + CI/CD",     "Dockerfile, docker-compose (5 services), GitHub Actions pytest"),
        (9,  "MCP Integration",    "FastMCP stdio server with 3 tools for Claude Desktop / Cursor"),
        (10, "LSTM Deep Learning", "LSTM(64)→Dropout→LSTM(32)→Dense(1) on 30-cycle sequences"),
        (11, "Graph Analytics",    "Neo4j similarity queries, component risk scoring, alert propagation"),
        (12, "README + Docs",      "Professional README with Mermaid diagram, API reference, roadmap"),
    ]

    for week, title, desc in weeks:
        st.markdown(
            f"""
            <div class="card" style="border:1px solid #334155">
                <span style="color:#64748b;font-size:0.78rem;font-weight:600">WEEK {week}</span>
                <span class="badge badge-normal" style="margin-left:0.5rem">✓ DONE</span>
                <div style="color:#86efac;font-weight:700;margin-top:0.3rem">{title}</div>
                <div style="color:#94a3b8;font-size:0.83rem">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
