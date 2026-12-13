"""Adaptive evidence routing with explainable chunk and role scores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence

import numpy as np

from eviroute.schemas import EvidenceChunk, RouteReason, RoutingDecision, WorkerRole


ROLE_DESCRIPTIONS: dict[WorkerRole, str] = {
    WorkerRole.MATH: "Solve numerical, mathematical, statistical, and equation-based questions.",
    WorkerRole.LOGIC: "Follow premises, causal relationships, implications, and multi-step reasoning.",
    WorkerRole.FACT: "Extract and verify factual statements, dates, names, and cited evidence.",
    WorkerRole.CODE: "Understand code, algorithms, software behaviour, and technical procedures.",
    WorkerRole.SUMMARY: "Summarize and synthesize the most relevant document information.",
}


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return one finite embedding vector per input string."""


class BgeM3Embedder:
    """Loads the public BGE-M3 model only when real inference is requested."""

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str | None = None,
                 batch_size: int = 8) -> None:
        if batch_size < 1:
            raise ValueError("embedding batch_size must be positive")
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("BGE-M3 requires sentence-transformers (Kaggle dependencies)") from exc
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return np.asarray(self._model.encode(list(texts), convert_to_numpy=True,
                                             batch_size=self.batch_size,
                                             show_progress_bar=False), dtype=np.float32)


@dataclass(frozen=True)
class RouterConfig:
    percentile: float = 75.0
    minimum_threshold: float | None = None
    fallback_top_k: int = 1
    multi_label: bool = True
    max_roles_per_chunk: int = 2
    role_similarity_floor: float = 0.25
    method: str = "adaptive_percentile"
    fixed_top_k: int = 3
    baseline_role: WorkerRole = WorkerRole.SUMMARY

    def __post_init__(self) -> None:
        if self.method not in {"adaptive_percentile", "fixed_top_k", "full_context_single_worker"}:
            raise ValueError("unsupported routing method")
        if not 0 <= self.percentile <= 100:
            raise ValueError("percentile must be between 0 and 100")
        if self.minimum_threshold is not None and not -1 <= self.minimum_threshold <= 1:
            raise ValueError("minimum_threshold must be a cosine score in [-1, 1]")
        if self.fallback_top_k < 1 or self.max_roles_per_chunk < 1 or self.fixed_top_k < 1:
            raise ValueError("top-k settings and max_roles_per_chunk must be positive")
        if not -1 <= self.role_similarity_floor <= 1:
            raise ValueError("role_similarity_floor must be in [-1, 1]")

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> RouterConfig:
        keys = {field for field in cls.__dataclass_fields__}
        settings = {key: values[key] for key in keys if key in values}
        if "baseline_role" in settings:
            settings["baseline_role"] = WorkerRole(settings["baseline_role"])
        return cls(**settings)


@dataclass(frozen=True)
class RoutingResult:
    adaptive_threshold: float
    decisions: tuple[RoutingDecision, ...]
    selection_rate: float

    @property
    def selected_chunk_ids(self) -> tuple[str, ...]:
        return tuple(decision.chunk_id for decision in self.decisions if decision.selected)


def _unit_rows(vectors: np.ndarray, expected_count: int, name: str) -> np.ndarray:
    data = np.asarray(vectors, dtype=np.float64)
    if data.ndim != 2 or data.shape[0] != expected_count or data.shape[1] == 0:
        raise ValueError(f"{name} must have one nonempty vector per input")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"{name} contains a non-finite value")
    norms = np.linalg.norm(data, axis=1)
    if np.any(norms == 0):
        raise ValueError(f"{name} contains a zero vector")
    return data / norms[:, None]


def route_evidence(
    query: str,
    chunks: Sequence[EvidenceChunk],
    embedder: Embedder,
    config: RouterConfig = RouterConfig(),
    role_descriptions: Mapping[WorkerRole, str] = ROLE_DESCRIPTIONS,
) -> RoutingResult:
    """Score all chunks, select evidence, then select worker roles per chunk.

    The threshold is max(minimum_threshold, percentile(chunk scores)). If the
    floor is unset, only the percentile applies. Ties are resolved in input
    order; all scores and decisions remain inspectable.
    """

    if config.method != "adaptive_percentile":
        raise ValueError("route_evidence requires adaptive_percentile configuration")
    if not query.strip():
        raise ValueError("query must not be empty")
    if not chunks:
        raise ValueError("at least one chunk is required")
    if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise ValueError("chunk IDs must be unique")
    if not role_descriptions:
        raise ValueError("at least one worker role is required")
    roles = tuple(role_descriptions)
    inputs = [query, *(chunk.text for chunk in chunks), *(role_descriptions[role] for role in roles)]
    vectors = _unit_rows(embedder.embed(inputs), len(inputs), "embeddings")
    scores = np.clip(vectors[1:1 + len(chunks)] @ vectors[0], -1, 1)
    percentile = float(np.percentile(scores, config.percentile))
    threshold = max(percentile, config.minimum_threshold) if config.minimum_threshold is not None else percentile
    selected = {index for index, score in enumerate(scores) if score >= threshold}
    fallback = set()
    if not selected:
        ranked = sorted(range(len(chunks)), key=lambda index: (-scores[index], index))
        fallback = set(ranked[:config.fallback_top_k])
        selected = fallback
    role_vectors = vectors[1 + len(chunks):]
    decisions: list[RoutingDecision] = []
    for index, chunk in enumerate(chunks):
        chosen = index in selected
        role_scores: dict[WorkerRole, float] = {}
        chosen_roles: list[WorkerRole] = []
        if chosen:
            role_scores, chosen_roles = _choose_roles(vectors[index + 1], role_vectors, roles, config)
        reason = (RouteReason.TOP_K_FALLBACK if index in fallback else
                  RouteReason.ABOVE_PERCENTILE_THRESHOLD if chosen else RouteReason.BELOW_THRESHOLD)
        decisions.append(RoutingDecision(
            chunk_id=chunk.chunk_id,
            affinity=float(scores[index]),
            adaptive_threshold=threshold,
            selected=chosen,
            roles=chosen_roles,
            role_affinities=role_scores,
            route_reason=reason,
        ))
    return RoutingResult(adaptive_threshold=threshold, decisions=tuple(decisions),
                         selection_rate=len(selected) / len(chunks))


def _choose_roles(
    chunk_vector: np.ndarray, role_vectors: np.ndarray,
    roles: tuple[WorkerRole, ...], config: RouterConfig,
) -> tuple[dict[WorkerRole, float], list[WorkerRole]]:
    affinities = np.clip(role_vectors @ chunk_vector, -1, 1)
    scores = {role: float(affinities[index]) for index, role in enumerate(roles)}
    ranked = sorted(roles, key=lambda role: (-scores[role], roles.index(role)))
    capacity = config.max_roles_per_chunk if config.multi_label else 1
    chosen = [role for role in ranked if scores[role] >= config.role_similarity_floor][:capacity]
    return scores, chosen or ranked[:1]


def route_fixed_top_k(
    query: str, chunks: Sequence[EvidenceChunk], embedder: Embedder,
    config: RouterConfig, role_descriptions: Mapping[WorkerRole, str] = ROLE_DESCRIPTIONS,
) -> RoutingResult:
    """Select a fixed number of best chunks with the adaptive router's role rule."""

    if config.method != "fixed_top_k":
        raise ValueError("route_fixed_top_k requires fixed_top_k configuration")
    if not query.strip() or not chunks or not role_descriptions:
        raise ValueError("query, chunks, and role descriptions are required")
    if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise ValueError("chunk IDs must be unique")
    roles = tuple(role_descriptions)
    inputs = [query, *(chunk.text for chunk in chunks), *(role_descriptions[role] for role in roles)]
    vectors = _unit_rows(embedder.embed(inputs), len(inputs), "embeddings")
    scores = np.clip(vectors[1:1 + len(chunks)] @ vectors[0], -1, 1)
    ranked = sorted(range(len(chunks)), key=lambda index: (-scores[index], index))
    selected = set(ranked[:config.fixed_top_k])
    threshold = float(scores[ranked[min(config.fixed_top_k, len(chunks)) - 1]])
    role_vectors = vectors[1 + len(chunks):]
    decisions = []
    for index, chunk in enumerate(chunks):
        chosen = index in selected
        role_scores, chosen_roles = (_choose_roles(vectors[index + 1], role_vectors, roles, config)
                                     if chosen else ({}, []))
        decisions.append(RoutingDecision(
            chunk_id=chunk.chunk_id, affinity=float(scores[index]), adaptive_threshold=threshold,
            selected=chosen, roles=chosen_roles, role_affinities=role_scores,
            route_reason=RouteReason.FIXED_TOP_K if chosen else RouteReason.BELOW_THRESHOLD,
        ))
    return RoutingResult(adaptive_threshold=threshold, decisions=tuple(decisions),
                         selection_rate=len(selected) / len(chunks))


def route_full_context(chunks: Sequence[EvidenceChunk], config: RouterConfig) -> RoutingResult:
    """Send every chunk to one worker without computing embedding scores."""

    if config.method != "full_context_single_worker":
        raise ValueError("route_full_context requires full_context_single_worker configuration")
    if not chunks or len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise ValueError("nonempty, unique chunks are required")
    decisions = tuple(RoutingDecision(
        chunk_id=chunk.chunk_id, affinity=0.0, adaptive_threshold=0.0,
        selected=True, roles=[config.baseline_role], route_reason=RouteReason.FULL_CONTEXT,
    ) for chunk in chunks)
    return RoutingResult(adaptive_threshold=0.0, decisions=decisions, selection_rate=1.0)


def route_with_method(
    query: str, chunks: Sequence[EvidenceChunk], embedder: Embedder,
    config: RouterConfig = RouterConfig(),
) -> RoutingResult:
    """Dispatch the proposed router or a documented comparison baseline."""

    if config.method == "adaptive_percentile":
        return route_evidence(query, chunks, embedder, config)
    if config.method == "fixed_top_k":
        return route_fixed_top_k(query, chunks, embedder, config)
    if not query.strip():
        raise ValueError("query must not be empty")
    return route_full_context(chunks, config)
