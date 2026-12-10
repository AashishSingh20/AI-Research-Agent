from research_agent.graph import build_graph
from research_agent.state import initialize_state


def main():
    """Run the research agent from the command line."""

    question = input("Enter your research question: ").strip()

    if not question:
        print("Research question cannot be empty.")
        return

    state = initialize_state(question)
    graph = build_graph()

    print("\nResearch started. Please wait...\n")

    result = graph.invoke(state)

    print("\n" + "=" * 60)
    print("RESEARCH REPORT")
    print("=" * 60)

    print(result["final_report"])

    print("\n" + "=" * 60)
    print("EXECUTION SUMMARY")
    print("=" * 60)

    print(f"Research tasks: {len(result['research_tasks'])}")
    print(f"Evidence collected: {len(result['evidence'])}")
    print(f"Research iterations: {result['iteration_count']}")
    print(f"Search calls: {result['search_call_count']}")
    print(f"LLM calls: {result['llm_call_count']}")
    print(f"Termination reason: {result['termination_reason']}")
    print(f"Report path: {result['report_path']}")

    if result["errors"]:
        print("\nErrors:")

        for error in result["errors"]:
            print(f"- {error}")
    else:
        print("Errors: None")


if __name__ == "__main__":
    main()