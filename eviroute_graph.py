"""Assembled LangGraph workflow for EviRoute."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from aevr import AEVR
from eviroute_ingestion import process_document
from langgraph_foundation import (
    CODE_NODE,
    FACT_NODE,
    LOGIC_NODE,
    MATH_NODE,
    SUMMARY_NODE,
    GraphState,
    executive_node,
    memory_node,
)


WORKER_NODE_NAMES = {
    "Math": "math_worker",
    "Logic": "logic_worker",
    "Fact": "fact_worker",
    "Code": "code_worker",
    "Summary": "summary_worker",
}

DOCUMENT_SLOT = "__document__"


def aevr_routing_node(state: GraphState) -> dict[str, Any]:
    """Process routed evidence for the query using the AEVR router."""
    bootstrap_chunks = state.get("routed_chunks", {}).get(DOCUMENT_SLOT, [])
    source_text = "\n\n".join(
        chunk.get("text", "") for chunk in bootstrap_chunks if chunk.get("text")
    )
    chunks = process_document(source_text)
    router = AEVR()
    routed_chunks = router.route_chunks(chunks)
    return {
        "routed_chunks": routed_chunks,
        "agent_responses": {},
        "conflict_flags": False,
    }


def determine_worker_paths(state: GraphState) -> list[str]:
    """Select worker branches based on which agents received routed chunks."""
    destinations: list[str] = []

    for agent_name, node_name in WORKER_NODE_NAMES.items():
        if state.get("routed_chunks", {}).get(agent_name):
            destinations.append(node_name)

    return destinations or ["memory_node"]


def build_initial_state(document_text: str, query: str) -> GraphState:
    """Create the bootstrap state used to start the graph."""
    return {
        "original_query": query,
        "routed_chunks": {
            DOCUMENT_SLOT: [
                {
                    "chunk_id": -1,
                    "text": document_text,
                    "embedding": [],
                }
            ]
        },
        "agent_responses": {},
        "conflict_flags": False,
        "final_answer": "",
    }


def build_eviroute_graph():
    """Build and compile the EviRoute LangGraph workflow."""
    builder = StateGraph(GraphState)

    builder.add_node("aevr_routing_node", aevr_routing_node)
    builder.add_node("math_worker", MATH_NODE)
    builder.add_node("logic_worker", LOGIC_NODE)
    builder.add_node("fact_worker", FACT_NODE)
    builder.add_node("code_worker", CODE_NODE)
    builder.add_node("summary_worker", SUMMARY_NODE)
    builder.add_node("memory_node", memory_node)
    builder.add_node("executive_node", executive_node)

    builder.add_edge(START, "aevr_routing_node")
    builder.add_conditional_edges(
        "aevr_routing_node",
        determine_worker_paths,
        list(WORKER_NODE_NAMES.values()) + ["memory_node"],
    )
    builder.add_edge(list(WORKER_NODE_NAMES.values()), "memory_node")
    builder.add_edge("memory_node", "executive_node")
    builder.add_edge("executive_node", END)

    return builder.compile()


graph = build_eviroute_graph()


if __name__ == "__main__":
    mock_text = """
    EviRoute ingests long technical documents and slices them into bounded chunks.
    The Math specialist evaluates quantitative claims and formula-heavy passages.
    The Logic specialist inspects consistency, contradictions, and deductive flow.
    The Fact specialist extracts grounded statements from source evidence.
    The Code specialist studies implementation implications and algorithm details.
    The Summary specialist compresses salient evidence into concise findings.

    In one section, the architecture claims the routing threshold should be dynamic.
    In another section, a summary incorrectly suggests the threshold can be static.
    The system resolves these contradictions through a Memory agent that weighs
    claims by calibrated reliability before the Executive agent produces an answer.
    """.strip()
    mock_query = "How does EviRoute resolve conflicting evidence during routing and synthesis?"

    initial_state = build_initial_state(mock_text, mock_query)

    print("Streaming graph state transitions:")
    for step, event in enumerate(graph.stream(initial_state, stream_mode="updates"), start=1):
        print(f"\nStep {step}")
        print(event)

    print("\nFinal graph state:")
    final_state = graph.invoke(initial_state)
    print(final_state)
