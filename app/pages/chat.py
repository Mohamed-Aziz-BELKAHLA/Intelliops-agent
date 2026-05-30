"""app/pages/chat.py — Chat interface for the IntelliOps ReAct agent."""

import streamlit as st

# ---------------------------------------------------------------------------
# Agent loader
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading IntelliOps Agent…")
def _get_agent():
    try:
        from agents.orchestrator import OrchestratorAgent
        return OrchestratorAgent(), True
    except Exception as exc:
        return str(exc), False


_MOCK_REPLIES = {
    "default": (
        "⚠️ Agent not available (check GROQ_API_KEY and DB connection). "
        "This is a mock response.\n\n"
        "In production the agent would:\n"
        "1. **Think** about which tool to use\n"
        "2. **Call** detect_anomalies / predict_rul / get_system_summary\n"
        "3. **Return** a concise finding with supporting numbers."
    ),
}


def _run(question: str) -> str:
    agent_obj, ok = _get_agent()
    if not ok:
        return _MOCK_REPLIES["default"] + f"\n\n*Error: {agent_obj}*"
    try:
        return agent_obj.run(question)
    except Exception as exc:
        return f"Agent error: {exc}"


# ---------------------------------------------------------------------------
# Suggested questions
# ---------------------------------------------------------------------------

SUGGESTIONS = [
    "What is the overall fleet health status?",
    "Which engines are in CRITICAL condition?",
    "Detect anomalies for engine 1",
    "Predict the RUL for engine 42",
    "What does sensor_14 measure?",
    "What should I do when RUL is below 30 cycles?",
    "How does the Isolation Forest anomaly score work?",
    "List the top 5 engines with the lowest RUL",
]

# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def render() -> None:
    st.markdown("## 💬 Chat Agent")

    # ── Session state ───────────────────────────────────────────────────
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = ""

    # ── Sidebar extras ──────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### 🛠️ Active Tools")
        tools_info = [
            ("🔵", "query_database"),
            ("🟣", "detect_anomalies"),
            ("🟢", "predict_rul"),
            ("🟠", "get_system_summary"),
            ("🩷", "search_documentation"),
        ]
        for dot, name in tools_info:
            st.markdown(
                f'<div style="font-size:0.82rem;padding:3px 0">{dot} '
                f'<code style="background:#0f172a;color:#cbd5e1;padding:1px 5px;border-radius:4px">'
                f"{name}</code></div>",
                unsafe_allow_html=True,
            )
        st.markdown("---")
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.session_state.pending_question = ""
            # also reset agent memory if loaded
            agent_obj, ok = _get_agent()
            if ok and hasattr(agent_obj, "_memory"):
                agent_obj._memory.clear()
            st.rerun()

        st.markdown("### ℹ️ Info")
        st.markdown(
            '<p style="font-size:0.78rem;color:#64748b">'
            "ReAct loop: Thought → Action → Observe → Answer.<br>"
            "Memory window: last 10 messages.</p>",
            unsafe_allow_html=True,
        )

    # ── Suggested questions ──────────────────────────────────────────────
    if not st.session_state.messages:
        st.markdown("#### 💡 Suggested Questions")
        cols = st.columns(2)
        for i, q in enumerate(SUGGESTIONS):
            with cols[i % 2]:
                if st.button(q, key=f"sug_{i}", use_container_width=True):
                    st.session_state.pending_question = q
                    st.rerun()
        st.markdown("<br>", unsafe_allow_html=True)

    # ── Chat history ─────────────────────────────────────────────────────
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="bubble-label" style="text-align:right">You</div>'
                f'<div style="display:flex;justify-content:flex-end">'
                f'<div class="bubble-user">{msg["content"]}</div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="bubble-label">⚙️ IntelliOps Agent</div>'
                f'<div class="bubble-agent">{msg["content"]}</div>',
                unsafe_allow_html=True,
            )

    # ── Input ────────────────────────────────────────────────────────────
    with st.form("chat_form", clear_on_submit=True):
        user_input = st.text_input(
            "Ask anything about the fleet…",
            value=st.session_state.pending_question,
            placeholder="e.g. Detect anomalies for engine 7",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Send ↵", use_container_width=True)

    if submitted and user_input.strip():
        question = user_input.strip()
        st.session_state.pending_question = ""
        st.session_state.messages.append({"role": "user", "content": question})

        with st.spinner("Agent thinking…"):
            answer = _run(question)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()
    elif st.session_state.pending_question:
        # triggered by suggestion button
        question = st.session_state.pending_question
        st.session_state.pending_question = ""
        st.session_state.messages.append({"role": "user", "content": question})
        with st.spinner("Agent thinking…"):
            answer = _run(question)
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()
