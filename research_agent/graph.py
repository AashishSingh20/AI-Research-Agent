
from langgraph.graph import StateGraph, START, END

from research_agent.state import ResearchState
from research_agent.nodes.planner import planner_node


def build_graph():
    """Build and compile the research workflow."""

    graph = StateGraph(ResearchState)

    graph.add_node("planner", planner_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", END)

    return graph.compile()
