"""Self-contained execution harness for the EviRoute LangGraph workflow."""

from __future__ import annotations

from eviroute_graph import build_initial_state, graph


MOCK_DOCUMENT = """
EviRoute is a hierarchical multi-agent system for long-context reasoning across very
large technical documents. The architecture first splits a source document into bounded
chunks, embeds each chunk, and routes the chunks to specialized workers.

One section states that the routing threshold must be adaptive and computed from the
document-specific distribution of chunk-to-prototype affinities. A later summary section
incorrectly claims the threshold is always static at 0.30 for every document.

The mathematical appendix says the Memory Agent resolves contradictions using a
reliability-weighted truth discovery method. It claims the Math agent has a reliability
of 0.90 for numerical claims, while the Summary agent has a lower reliability for broad
claims. Another contradictory note says all agents should be treated as equally reliable,
which conflicts with the appendix.

The implementation notes say the Executive Agent aggregates resolved evidence with a
posterior belief update that combines a prior answer hypothesis with likelihood terms
derived from reliability-calibrated agent evidence. A short summary paragraph instead
says the Executive Agent simply picks the majority vote, which contradicts the detailed
design.
""".strip()

SAMPLE_QUERY = (
    "How does EviRoute handle contradictions and produce the final answer?"
)


def main() -> None:
    initial_state = build_initial_state(MOCK_DOCUMENT, SAMPLE_QUERY)

    print("=== EviRoute Test Run ===")
    print(f"Query: {SAMPLE_QUERY}")
    print("\n=== Streaming State Updates ===")

    for step, event in enumerate(graph.stream(initial_state, stream_mode="updates"), start=1):
        print(f"\n[Step {step}]")

        for node_name, node_update in event.items():
            print(f"Node: {node_name}")

            if node_name == "aevr_routing_node":
                routed_chunks = node_update.get("routed_chunks", {})
                routed_agents = [
                    f"{agent}={len(chunks)}"
                    for agent, chunks in routed_chunks.items()
                    if agent != "__document__" and chunks
                ]
                if routed_agents:
                    print("  Routed agents:", ", ".join(routed_agents))
                else:
                    print("  Routed agents: none")
                continue

            if node_name.endswith("_worker"):
                agent_responses = node_update.get("agent_responses", {})
                for agent_name, responses in agent_responses.items():
                    for response in responses:
                        print(
                            "  Worker output:",
                            f"agent={agent_name}",
                            f"claim={response.get('claim')!r}",
                            f"confidence={response.get('confidence_score')}",
                        )
                continue

            if node_name == "memory_node":
                print(
                    "  Memory trigger:",
                    f"conflict_flags={node_update.get('conflict_flags')}",
                )
                memory_facts = node_update.get("agent_responses", {}).get("Memory", [])
                for fact in memory_facts:
                    print(
                        "  Resolved fact:",
                        f"claim={fact.get('claim')!r}",
                        f"confidence={fact.get('confidence_score')}",
                        f"supporting_agents={fact.get('supporting_agents')}",
                    )
                continue

            if node_name == "executive_node":
                print("  Executive final answer:")
                print(f"  {node_update.get('final_answer', '')}")

    print("\n=== Final State ===")
    final_state = graph.invoke(initial_state)
    print("Conflict flags:", final_state.get("conflict_flags"))
    print("Final answer:")
    print(final_state.get("final_answer", ""))


if __name__ == "__main__":
    main()
