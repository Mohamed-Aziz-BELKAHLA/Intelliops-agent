"""
agents/orchestrator.py
----------------------
LangGraph ReAct orchestrator with rolling conversation memory.

Loop: Thought → Action → Observe → (repeat) → Answer

MCP integration
---------------
The orchestrator can optionally merge tools loaded from MCP servers alongside
the built-in LangChain tools.  Two usage patterns are supported:

  # Sync (no MCP):
  agent = OrchestratorAgent()

  # Async (with MCP, recommended for FastAPI / async contexts):
  agent, mcp_client = await OrchestratorAgent.with_mcp("mcp/config.json")
  try:
      answer = agent.run("What is the status of engine 42?")
  finally:
      await mcp_client.__aexit__(None, None, None)
"""

from __future__ import annotations

import os
import logging
from collections import deque

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode

from .tools import get_tools

load_dotenv()

log = logging.getLogger(__name__)

_SEP  = "─" * 64
_DSEP = "═" * 64

SYSTEM_PROMPT = """\
You are IntelliOps Agent, an intelligent predictive-maintenance assistant.

You follow the ReAct (Reason + Act) strategy on every turn:

  Thought  — Begin every reply with "Thought: <one sentence explaining your plan>".
  Action   — Call the most appropriate tool.
  Observe  — Read the result and decide whether another tool call is needed.
  Answer   — Once you have enough information, give a concise final answer
             that leads with the key finding, then supporting numbers.

Available tools:
  query_database     — convert a natural-language question to SQL and run it
  detect_anomalies   — Isolation Forest anomaly scoring for a specific engine_id
  predict_rul        — Random Forest RUL prediction + risk level for a specific engine_id
  get_system_summary — fleet-wide health snapshot (anomaly rates, avg RUL, risk counts)

Rules:
  • Always write "Thought: ..." before calling a tool.
  • Use detect_anomalies / predict_rul for single-engine questions.
  • Start fleet-wide questions with get_system_summary.
  • Risk levels: CRITICAL < 30 cycles  |  WARNING < 60  |  NORMAL ≥ 60.\
"""


class OrchestratorAgent:
    """ReAct LangGraph agent with a rolling conversation memory window.

    Parameters
    ----------
    model:
        Groq model name.
    temperature:
        LLM sampling temperature (0 = deterministic).
    memory_size:
        Maximum number of messages kept in the rolling window.
    mcp_tools:
        Optional list of LangChain-compatible tools loaded from an MCP server
        via :func:`load_mcp_tools`.  They are appended to the built-in tool set
        so the agent can call them alongside the native tools.
    """

    def __init__(
        self,
        model: str = "llama-3.3-70b-versatile",
        temperature: float = 0.0,
        memory_size: int = 10,
        mcp_tools: list | None = None,
    ):
        self.llm = ChatGroq(
            model=model,
            temperature=temperature,
            api_key=os.getenv("GROQ_API_KEY"),
        )
        # Merge built-in LangChain tools with any MCP-sourced tools
        self.tools = get_tools() + (mcp_tools or [])
        self.llm_with_tools = self.llm.bind_tools(self.tools)
        # Rolling window — stores HumanMessage / AIMessage pairs only
        self._memory: deque = deque(maxlen=memory_size)
        self.graph = self._build_graph()

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def _build_graph(self):
        tool_node = ToolNode(self.tools)

        def call_model(state: MessagesState) -> dict:
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
            return {"messages": [self.llm_with_tools.invoke(messages)]}

        def should_continue(state: MessagesState) -> str:
            last = state["messages"][-1]
            return "tools" if getattr(last, "tool_calls", None) else END

        graph = StateGraph(MessagesState)
        graph.add_node("agent", call_model)
        graph.add_node("tools", tool_node)
        graph.set_entry_point("agent")
        graph.add_conditional_edges(
            "agent", should_continue, {"tools": "tools", END: END}
        )
        graph.add_edge("tools", "agent")
        return graph.compile()

    # ------------------------------------------------------------------
    # Step rendering
    # ------------------------------------------------------------------

    @staticmethod
    def _print_step(msg) -> None:
        """Render a single graph message in ReAct format."""
        if isinstance(msg, AIMessage):
            if msg.content:
                print(f"\n{_SEP}")
                print(f"[Thought]\n{msg.content}")
            if getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    args_str = ", ".join(
                        f"{k}={v!r}" for k, v in (tc.get("args") or {}).items()
                    )
                    print(f"[Action]  {tc['name']}({args_str})")
        elif isinstance(msg, ToolMessage):
            preview = msg.content[:500]
            if len(msg.content) > 500:
                preview += "\n… (truncated)"
            print(f"[Observe]\n{preview}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, question: str) -> str:
        """Run one question through the ReAct loop.

        Prints each Thought / Action / Observe step to stdout as the graph
        executes, then returns the agent's final answer as a string.

        Conversation context (last `memory_size` messages) is carried across
        successive calls to enable multi-turn dialogue.
        """
        print(f"\n{_DSEP}")
        print(f"[Question] {question}")

        # Add question to the rolling memory window
        self._memory.append(HumanMessage(content=question))

        final_answer = ""

        # stream_mode="updates" yields only the *new* messages at each step,
        # so we never re-print messages from earlier iterations.
        for event in self.graph.stream(
            {"messages": list(self._memory)},
            stream_mode="updates",
        ):
            for node_output in event.values():
                for msg in node_output.get("messages", []):
                    self._print_step(msg)
                    # The last AIMessage with no tool_calls is the final answer
                    if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
                        final_answer = msg.content

        # Persist the assistant's reply so future turns have context
        if final_answer:
            self._memory.append(AIMessage(content=final_answer))

        print(f"\n{_SEP}")
        print(f"[Answer]\n{final_answer}")
        print(_SEP)
        return final_answer

    def stream(self, query: str):
        """Yield raw LangGraph update events for programmatic / streaming use.

        Does not mutate conversation memory — use `run()` for interactive turns.
        """
        messages = list(self._memory) + [HumanMessage(content=query)]
        yield from self.graph.stream(
            {"messages": messages},
            stream_mode="updates",
        )

    # ------------------------------------------------------------------
    # MCP factory
    # ------------------------------------------------------------------

    @classmethod
    async def with_mcp(
        cls,
        config_path: str = "mcp/config.json",
        **kwargs,
    ) -> tuple[OrchestratorAgent, object]:
        """Async factory: create an agent with MCP tools pre-loaded.

        Starts the MCP server process(es) defined in *config_path* and converts
        their tools to LangChain format so the agent can call them alongside the
        built-in tools.

        Returns ``(agent, mcp_client)``.  Keep *mcp_client* alive for as long as
        the agent is in use; close it when done::

            agent, mcp_client = await OrchestratorAgent.with_mcp()
            try:
                print(agent.run("Fleet status?"))
            finally:
                await mcp_client.__aexit__(None, None, None)
        """
        tools, client = await load_mcp_tools(config_path)
        return cls(mcp_tools=tools, **kwargs), client


# ---------------------------------------------------------------------------
# Module-level MCP helper
# ---------------------------------------------------------------------------

async def load_mcp_tools(
    config_path: str = "mcp/config.json",
) -> tuple[list, object]:
    """Start MCP servers from *config_path* and return LangChain tools + client.

    The caller is responsible for keeping the returned *client* alive while
    the tools are in use (the client owns the server subprocess).  Call
    ``await client.__aexit__(None, None, None)`` to shut it down cleanly.

    Parameters
    ----------
    config_path:
        Path to an MCP config JSON file with a top-level ``mcpServers`` key
        (same format used by Claude Desktop and ``mcp/config.json``).

    Returns
    -------
    (tools, client)
        *tools* — list of LangChain ``BaseTool`` instances ready to pass as
        ``mcp_tools`` to :class:`OrchestratorAgent`.
        *client* — the live ``MultiServerMCPClient``; keep it referenced.
    """
    import json
    from pathlib import Path
    from langchain_mcp_adapters.client import MultiServerMCPClient

    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    servers = raw.get("mcpServers", raw)  # handle bare-servers format too

    client = MultiServerMCPClient(servers)
    await client.__aenter__()
    tools = client.get_tools()

    log.info(
        "MCP: loaded %d tool(s) from %s — %s",
        len(tools),
        config_path,
        [t.name for t in tools],
    )
    return tools, client
