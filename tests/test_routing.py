import numpy as np
import pytest

from eviroute.routing import RouterConfig, route_evidence
from eviroute.schemas import EvidenceChunk, RouteReason, WorkerRole


class FixedEmbedder:
    def __init__(self, vectors: dict[str, tuple[float, ...]]) -> None:
        self.vectors = vectors

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray([self.vectors[text] for text in texts], dtype=np.float32)


def chunks() -> list[EvidenceChunk]:
    return [EvidenceChunk(chunk_id=f"c{index}", document_id="d", text=text,
                          start_offset=index * 10, end_offset=index * 10 + len(text))
            for index, text in enumerate(("strong", "relevant", "distractor"))]


def test_percentile_routes_relevant_chunks_to_bounded_roles() -> None:
    descriptions = {WorkerRole.MATH: "math work", WorkerRole.FACT: "fact work"}
    embedder = FixedEmbedder({
        "question": (1, 0), "strong": (1, 0), "relevant": (.8, .6),
        "distractor": (0, 1), "math work": (1, 0), "fact work": (0, 1),
    })
    result = route_evidence("question", chunks(), embedder,
                            RouterConfig(percentile=50, max_roles_per_chunk=1), descriptions)

    assert result.selected_chunk_ids == ("c0", "c1")
    assert result.selection_rate == pytest.approx(2 / 3)
    assert result.adaptive_threshold == pytest.approx(.8)
    assert result.decisions[0].roles == [WorkerRole.MATH]
    assert result.decisions[1].roles == [WorkerRole.MATH]
    assert result.decisions[1].role_affinities[WorkerRole.FACT] == pytest.approx(.6)
    assert result.decisions[2].route_reason == RouteReason.BELOW_THRESHOLD
    assert result.decisions[2].roles == []


def test_floor_can_trigger_top_k_fallback_and_multilabel_routing() -> None:
    descriptions = {WorkerRole.MATH: "math work", WorkerRole.FACT: "fact work"}
    embedder = FixedEmbedder({
        "question": (1, 0), "strong": (.8, .6), "relevant": (.6, .8),
        "distractor": (0, 1), "math work": (1, 0), "fact work": (0, 1),
    })
    result = route_evidence("question", chunks(), embedder,
                            RouterConfig(percentile=75, minimum_threshold=.9, fallback_top_k=2,
                                         max_roles_per_chunk=2, role_similarity_floor=.5), descriptions)

    assert result.adaptive_threshold == .9
    assert result.selected_chunk_ids == ("c0", "c1")
    assert all(decision.route_reason == RouteReason.TOP_K_FALLBACK for decision in result.decisions[:2])
    assert result.decisions[0].roles == [WorkerRole.MATH, WorkerRole.FACT]


def test_invalid_embedding_and_configuration_fail_explicitly() -> None:
    descriptions = {WorkerRole.FACT: "fact work"}
    vectors = {"question": (1, 0), "strong": (0, 0), "relevant": (1, 0),
               "distractor": (0, 1), "fact work": (0, 1)}
    with pytest.raises(ValueError, match="zero vector"):
        route_evidence("question", chunks(), FixedEmbedder(vectors), role_descriptions=descriptions)
    with pytest.raises(ValueError, match="percentile"):
        RouterConfig(percentile=101)
    with pytest.raises(ValueError, match="unique"):
        route_evidence("question", [chunks()[0], chunks()[0]], FixedEmbedder(vectors),
                       role_descriptions=descriptions)
