from langgraph.graph import StateGraph, START, END

from research_agent.state import ResearchState
from research_agent.nodes.planner import planner_node
from research_agent.nodes.researcher import researcher_node


def build_graph():
    """Build and compile the research workflow."""

    # Create a graph using our research state.
    graph = StateGraph(ResearchState)

    # Register the nodes.
    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)

    # Define the execution order.
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", END)

    # Compile the graph into an executable workflow.
    return graph.compile()