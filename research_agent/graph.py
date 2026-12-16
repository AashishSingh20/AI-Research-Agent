from langgraph.graph import StateGraph, START, END

from research_agent.state import ResearchState
from research_agent.nodes.planner import planner_node
from research_agent.nodes.researcher import researcher_node
from research_agent.nodes.evaluator import evaluator_node
from research_agent.nodes.follow_up import follow_up_node
from research_agent.nodes.reporter import reporter_node

from research_agent.routing import (
    route_after_planner,
    termination_check_node,
    route_after_termination_check,
    route_after_follow_up,
)


def build_graph():
    graph = StateGraph(ResearchState)

    # Register nodes.
    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("evaluator", evaluator_node)
    graph.add_node("termination_check", termination_check_node)
    graph.add_node("follow_up", follow_up_node)
    graph.add_node("reporter", reporter_node)

    # Connect fixed edges.
    graph.add_edge(START, "planner")
    graph.add_edge("researcher", "evaluator")
    graph.add_edge("evaluator", "termination_check")

    # Decide whether planning succeeded.
    graph.add_conditional_edges(
        "planner",
        route_after_planner,
        {
            "continue": "researcher",
            "stop": "reporter",
        },
    )

    # Decide whether more research is needed.
    graph.add_conditional_edges(
        "termination_check",
        route_after_termination_check,
        {
            "continue": "follow_up",
            "stop": "reporter",
        },
    )

    # Decide whether another research round is possible.
    graph.add_conditional_edges(
        "follow_up",
        route_after_follow_up,
        {
            "continue": "researcher",
            "stop": "reporter",
        },
    )
    graph.add_edge("reporter", END)
    return graph.compile()