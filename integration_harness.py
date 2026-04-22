"""Small end-to-end harness for EviRoute ingestion and AEVR routing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aevr import AEVR
from eviroute_ingestion import process_document


SAMPLE_TEXT = """
EviRoute is designed to improve long-context reasoning over very large documents.
The system first splits a document into bounded slices and embeds each slice into
vector space. Those embeddings are then compared against specialized routing
prototypes so that only relevant evidence reaches each downstream agent.

The Math agent focuses on quantitative derivations, calculations, and equations.
The Logic agent focuses on formal structure, entailment, contradiction detection,
and consistency across claims. The Fact agent extracts grounded statements and
checks whether evidence supports them.

The Code agent handles algorithmic reasoning, implementation details, pseudocode,
and software behavior. The Summary agent compresses findings while preserving
key claims. The Memory agent reconciles disagreements across parallel agent
outputs. The Critic agent pressure-tests the final interpretation and searches
for blind spots or weak inferences.
""".strip()


def run_pipeline(text: str) -> dict[str, Any]:
    """Run document processing and AEVR routing end to end."""
    chunks = process_document(text)
    router = AEVR()
    routing_map = router.route_chunks(chunks)

    return {
        "num_chunks": len(chunks),
        "agents": {
            agent_name: {
                "num_chunks": len(agent_chunks),
                "chunk_ids": [chunk["chunk_id"] for chunk in agent_chunks],
            }
            for agent_name, agent_chunks in routing_map.items()
        },
    }


def _load_text(input_path: str | None) -> str:
    """Load input text from a file path or fall back to the built-in sample."""
    if input_path is None:
        return SAMPLE_TEXT

    return Path(input_path).read_text(encoding="utf-8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run the EviRoute ingestion and AEVR routing pipeline."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Optional path to a UTF-8 text file. Uses a built-in sample if omitted.",
    )
    args = parser.parse_args()

    document_text = _load_text(args.input)
    results = run_pipeline(document_text)
    print(json.dumps(results, indent=2))
