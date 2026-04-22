"""Adaptive Evidence-Aware Vector Router for EviRoute."""

from __future__ import annotations

from typing import Any

import numpy as np

from eviroute_ingestion import _get_embedding_model


AGENT_NAMES = (
    "Math",
    "Logic",
    "Fact",
    "Code",
    "Summary",
    "Memory",
    "Critic",
)


class AEVR:
    """Route embedded chunks to specialized agent prototypes."""

    def __init__(self, seed: int = 42) -> None:
        model = _get_embedding_model()
        embedding_dim = model.get_sentence_embedding_dimension()
        if embedding_dim is None:
            raise ValueError("Unable to determine embedding dimension from the model.")

        rng = np.random.default_rng(seed)
        prototype_matrix = rng.standard_normal(
            (len(AGENT_NAMES), embedding_dim), dtype=np.float32
        )
        prototype_norms = np.linalg.norm(prototype_matrix, axis=1, keepdims=True)
        prototype_norms = np.maximum(prototype_norms, 1e-12)
        normalized_prototypes = prototype_matrix / prototype_norms

        self.prototype_vectors: dict[str, np.ndarray] = {
            agent_name: normalized_prototypes[index]
            for index, agent_name in enumerate(AGENT_NAMES)
        }
        self._prototype_matrix = normalized_prototypes

    def calculate_affinities(self, chunk_embeddings: np.ndarray) -> np.ndarray:
        """Compute cosine similarities between chunks and all agent prototypes."""
        embeddings = np.asarray(chunk_embeddings, dtype=np.float32)
        if embeddings.ndim != 2:
            raise ValueError("chunk_embeddings must be a 2D array of shape (n_chunks, dim)")

        chunk_norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        chunk_norms = np.maximum(chunk_norms, 1e-12)
        normalized_chunks = embeddings / chunk_norms

        return normalized_chunks @ self._prototype_matrix.T

    def compute_dynamic_threshold(
        self,
        affinities_matrix: np.ndarray,
        percentile: float = 85,
        tau_min: float = 0.3,
    ) -> float:
        """Compute a document-specific routing threshold with a hard lower bound."""
        affinities = np.asarray(affinities_matrix, dtype=np.float32)
        if affinities.size == 0:
            return float(tau_min)

        adaptive_tau = float(np.percentile(affinities, percentile))
        return max(adaptive_tau, tau_min)

    def route_chunks(
        self,
        chunks: list[dict[str, Any]],
        percentile: float = 85,
        tau_min: float = 0.3,
    ) -> dict[str, list[dict[str, Any]]]:
        """Assign chunks to agents when their affinity exceeds the adaptive threshold."""
        routing_map: dict[str, list[dict[str, Any]]] = {
            agent_name: [] for agent_name in AGENT_NAMES
        }
        if not chunks:
            return routing_map

        chunk_embeddings = np.vstack(
            [np.asarray(chunk["embedding"], dtype=np.float32) for chunk in chunks]
        )
        affinities_matrix = self.calculate_affinities(chunk_embeddings)
        adaptive_tau = self.compute_dynamic_threshold(
            affinities_matrix,
            percentile=percentile,
            tau_min=tau_min,
        )

        routing_mask = affinities_matrix >= adaptive_tau

        for agent_index, agent_name in enumerate(AGENT_NAMES):
            matched_indices = np.flatnonzero(routing_mask[:, agent_index])
            routing_map[agent_name] = [
                {
                    **chunks[chunk_index],
                    "affinity": float(affinities_matrix[chunk_index, agent_index]),
                    "tau_adaptive": adaptive_tau,
                }
                for chunk_index in matched_indices
            ]

        return routing_map
