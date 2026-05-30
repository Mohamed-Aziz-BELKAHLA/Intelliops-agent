"""
streamlit_app.py — IntelliOps Agent entry point
Run: streamlit run streamlit_app.py
"""

import streamlit as st

st.set_page_config(
    page_title="IntelliOps Agent",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global dark-theme CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* ── base ── */
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #0f172a;
        color: #cbd5e1;
    }
    [data-testid="stSidebar"] {
        background-color: #1e293b;
        border-right: 1px solid #334155;
    }
    [data-testid="stSidebar"] * { color: #cbd5e1; }

    /* ── cards ── */
    .card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 0.75rem;
    }
    .kpi-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .kpi-value { font-size: 2rem; font-weight: 700; line-height: 1.1; }
    .kpi-label { font-size: 0.78rem; color: #94a3b8; margin-top: 0.25rem; }

    /* ── badges ── */
    .badge {
        display: inline-block;
        padding: 0.15rem 0.6rem;
        border-radius: 9999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
    }
    .badge-critical { background: #7f1d1d; color: #fca5a5; }
    .badge-warning  { background: #78350f; color: #fcd34d; }
    .badge-normal   { background: #14532d; color: #86efac; }
    .badge-info     { background: #1e3a5f; color: #93c5fd; }

    /* ── inputs ── */
    [data-testid="stTextInput"] input,
    [data-testid="stSelectbox"] select,
    [data-testid="stMultiSelect"] {
        background-color: #1e293b !important;
        color: #cbd5e1 !important;
        border-color: #475569 !important;
    }

    /* ── chat bubbles ── */
    .bubble-user {
        background: #1d4ed8;
        color: #eff6ff;
        border-radius: 16px 16px 4px 16px;
        padding: 0.7rem 1rem;
        margin: 0.4rem 0;
        max-width: 78%;
        margin-left: auto;
        word-wrap: break-word;
    }
    .bubble-agent {
        background: #1e293b;
        border: 1px solid #334155;
        color: #cbd5e1;
        border-radius: 16px 16px 16px 4px;
        padding: 0.7rem 1rem;
        margin: 0.4rem 0;
        max-width: 85%;
        word-wrap: break-word;
    }
    .bubble-label {
        font-size: 0.7rem;
        color: #64748b;
        margin-bottom: 0.2rem;
    }

    /* ── tabs ── */
    [data-testid="stTab"] { color: #94a3b8; }
    [aria-selected="true"] { color: #38bdf8 !important; border-bottom-color: #38bdf8 !important; }

    /* ── tables ── */
    [data-testid="stDataFrame"] { background: #1e293b; border-radius: 8px; }

    /* ── misc ── */
    h1, h2, h3 { color: #f1f5f9; }
    .stButton > button {
        background-color: #1e40af;
        color: white;
        border: none;
        border-radius: 8px;
    }
    .stButton > button:hover { background-color: #2563eb; }
    hr { border-color: #334155; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ IntelliOps Agent")
    st.markdown('<hr style="border-color:#334155;margin:0.5rem 0 1rem">', unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["🏠 Home", "📊 Dashboard", "💬 Chat Agent", "🔍 Engine Details"],
        label_visibility="collapsed",
    )

    st.markdown('<hr style="border-color:#334155;margin:1rem 0">', unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:0.7rem;color:#475569;text-align:center">'
        "IntelliOps v1.0 · Week 5</p>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Route to page
# ---------------------------------------------------------------------------
if page == "🏠 Home":
    from app.pages.home import render
    render()
elif page == "📊 Dashboard":
    from app.pages.dashboard import render
    render()
elif page == "💬 Chat Agent":
    from app.pages.chat import render
    render()
elif page == "🔍 Engine Details":
    from app.pages.engine_details import render
    render()
