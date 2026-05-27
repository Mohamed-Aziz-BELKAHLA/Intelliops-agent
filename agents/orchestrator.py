import os
from typing import Any
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from .tools import get_tools


SYSTEM_PROMPT = """You are IntelliOps Agent, an intelligent operations assistant.
You help analyze infrastructure metrics, detect anomalies, query databases, and
provide actionable insights. Use the available tools to answer questions and
solve operational problems."""


class OrchestratorAgent:
    def __init__(self, model: str = "gpt-4o", temperature: float = 0.0):
        self.llm = ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=os.getenv("OPENAI_API_KEY"),
        )
        self.tools = get_tools()
        self.llm_with_tools = self.llm.bind_tools(self.tools)
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        from langgraph.graph import MessagesState
        from langgraph.prebuilt import ToolNode

        tool_node = ToolNode(self.tools)

        def call_model(state: MessagesState) -> dict:
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
            response = self.llm_with_tools.invoke(messages)
            return {"messages": [response]}

        def should_continue(state: MessagesState) -> str:
            last = state["messages"][-1]
            if hasattr(last, "tool_calls") and last.tool_calls:
                return "tools"
            return END

        graph = StateGraph(MessagesState)
        graph.add_node("agent", call_model)
        graph.add_node("tools", tool_node)
        graph.set_entry_point("agent")
        graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
        graph.add_edge("tools", "agent")
        return graph.compile()

    def run(self, query: str) -> str:
        result = self.graph.invoke({"messages": [HumanMessage(content=query)]})
        return result["messages"][-1].content

    def stream(self, query: str):
        for chunk in self.graph.stream({"messages": [HumanMessage(content=query)]}):
            yield chunk
