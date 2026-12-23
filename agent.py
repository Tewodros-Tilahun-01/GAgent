"""Minimal LangGraph agent boilerplate."""

from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

llm = ChatOpenAI(model="gpt-4o-mini")


def call_llm(state: AgentState) -> AgentState:
    """Send the current messages to the LLM and append its reply."""
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)
    graph.add_node("llm", call_llm)
    graph.set_entry_point("llm")
    graph.add_edge("llm", END)
    return graph.compile()


# ---------------------------------------------------------------------------
# Public helper
# ---------------------------------------------------------------------------

def run_agent(question: str) -> str:
    """Run the graph on a single question and return the final answer."""
    app = build_graph()
    result = app.invoke({"messages": [HumanMessage(content=question)]})
    last = result["messages"][-1]
    return last.content if isinstance(last, AIMessage) else str(last)
