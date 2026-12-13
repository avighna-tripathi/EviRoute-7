import pytest

from eviroute.agents import (
    GeneratedClaim, MockClaimGenerator, ROLE_INSTRUCTIONS, SpecialistAgent, run_routed_workers,
)
from eviroute.routing import RoutingResult
from eviroute.schemas import AgentRole, EvidenceChunk, RoutingDecision


def chunk(chunk_id: str, text: str, page: int = 2) -> EvidenceChunk:
    return EvidenceChunk(chunk_id=chunk_id, document_id="paper", page_number=page,
                         start_offset=0, end_offset=len(text), text=text)


def test_seven_roles_share_contract_and_keep_distinct_instructions() -> None:
    evidence = chunk("c1", "The trial reports 82 percent accuracy.")
    assert len(ROLE_INSTRUCTIONS) == 7
    assert len(set(ROLE_INSTRUCTIONS.values())) == 7
    for role in ROLE_INSTRUCTIONS:
        claim = SpecialistAgent(role, MockClaimGenerator()).run("What did the trial report?", [evidence])
        assert claim.agent_role == role
        assert claim.evidence[0].quote in evidence.text
        assert claim.evidence[0].document_id == evidence.document_id
        assert claim.evidence[0].page_number == evidence.page_number
        assert claim.uncertainty and "Mock" in claim.uncertainty
        assert claim.contradictions == []
    with pytest.raises(ValueError, match="not a specialist"):
        SpecialistAgent(AgentRole.EXECUTIVE, MockClaimGenerator())


def test_routed_execution_invokes_only_assigned_roles_and_chunks() -> None:
    chunks = [chunk("c1", "A factual finding."), chunk("c2", "A code example.")]
    decisions = (
        RoutingDecision(chunk_id="c1", affinity=.8, adaptive_threshold=.7, selected=True,
                        roles=["fact", "summary"], route_reason="above_percentile_threshold"),
        RoutingDecision(chunk_id="c2", affinity=.2, adaptive_threshold=.7, selected=False,
                        roles=[], route_reason="below_threshold"),
    )
    routing = RoutingResult(adaptive_threshold=.7, decisions=decisions, selection_rate=.5)
    claims = run_routed_workers("What is found?", chunks, routing, MockClaimGenerator())
    assert [claim.agent_role for claim in claims] == [AgentRole.FACT, AgentRole.SUMMARY]
    assert all([ref.chunk_id for ref in claim.evidence] == ["c1"] for claim in claims)
    assert len({claim.claim_id for claim in claims}) == 2


def test_specialist_rejects_a_fabricated_citation() -> None:
    class BadGenerator:
        def generate(self, request):
            return GeneratedClaim(claim="An unsupported result", confidence=.9, status="supported",
                                  evidence=[{"chunk_id": request.chunks[0].chunk_id,
                                             "quote": "a phrase absent from the source"}])

    with pytest.raises(ValueError, match="quote a supplied chunk"):
        SpecialistAgent(AgentRole.FACT, BadGenerator()).run("What happened?", [chunk("c1", "Real text")])
