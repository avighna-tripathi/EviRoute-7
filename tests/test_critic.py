import pytest
from pydantic import ValidationError

from eviroute.agents import MockClaimGenerator, SpecialistAgent
from eviroute.critic import CriticConfig, SupportVerdict, review_claims
from eviroute.memory import build_memory
from eviroute.schemas import AgentRole, CriticAction, CriticResult, EvidenceChunk, MemoryRecord, SpecialistClaim


def source() -> EvidenceChunk:
    return EvidenceChunk(chunk_id="c1", document_id="paper", page_number=3,
                         start_offset=0, end_offset=19, text="The result was 82%.")


def claim(claim_id: str = "a", text: str = "The result was 82%.",
          **changes) -> SpecialistClaim:
    data = dict(claim_id=claim_id, agent_role="fact", claim=text,
                evidence=[{"chunk_id": "c1", "document_id": "paper", "page_number": 3,
                           "quote": "The result was 82%."}], confidence=.8, status="supported")
    data.update(changes)
    return SpecialistClaim(**data)


def test_exact_extract_is_kept_but_interpretation_requires_verification() -> None:
    exact = claim()
    interpreted = claim("b", "The method is generally accurate.")
    results = review_claims([exact, interpreted], [source()])
    assert results[0].recommended_action == CriticAction.KEEP
    assert results[0].supported
    assert results[1].recommended_action == CriticAction.REVISE
    assert "semantic_support_unverified" in results[1].issues
    assert not results[1].supported


def test_bad_citation_is_rejected_even_if_text_looks_extractive() -> None:
    bad = claim(evidence=[{"chunk_id": "c1", "document_id": "paper", "page_number": 3,
                           "quote": "The result was 72%."}])
    result = review_claims([bad], [source()])[0]
    assert result.recommended_action == CriticAction.REJECT
    assert "quote_not_in_chunk:c1" in result.issues
    assert not result.repair_required


def test_source_metadata_must_match_the_cited_chunk() -> None:
    bad = claim(evidence=[{"chunk_id": "c1", "document_id": "another-paper",
                           "quote": "The result was 82%."}])
    result = review_claims([bad], [source()])[0]
    assert result.recommended_action == CriticAction.REJECT
    assert "source_mismatch:c1" in result.issues


def test_conflict_from_claim_or_memory_prevents_keep() -> None:
    a = claim(contradictions=["b"])
    b = claim("b", "The result was 72%.")
    memory = MemoryRecord(memory_id="m", claim_ids=["a", "b"],
                          canonical_claim=a.claim, supporting_claim_ids=["a"],
                          conflicting_claim_ids=["b"], truth_probability=.55)
    results = review_claims([a, b], [source()], [memory])
    assert all(result.recommended_action == CriticAction.REVISE for result in results)
    assert all("explicit_contradiction" in result.issues for result in results)
    assert all("memory_conflict" in result.issues for result in results)


def test_pluggable_verifier_can_reject_semantic_mismatch() -> None:
    class RejectingVerifier:
        def assess(self, claim, evidence):
            return SupportVerdict.UNSUPPORTED

    result = review_claims([claim()], [source()], verifier=RejectingVerifier())[0]
    assert result.recommended_action == CriticAction.REJECT
    assert "meaning_not_supported_by_evidence" in result.issues


def test_low_memory_probability_requires_review_when_threshold_is_set() -> None:
    memory = MemoryRecord(memory_id="m", claim_ids=["a"], canonical_claim="The result was 82%.",
                          supporting_claim_ids=["a"], truth_probability=.4)
    result = review_claims([claim()], [source()], [memory],
                           config=CriticConfig(minimum_memory_probability=.6))[0]
    assert result.recommended_action == CriticAction.REVISE
    assert "low_memory_probability" in result.issues


def test_local_worker_memory_and_critic_records_interoperate() -> None:
    chunk = source()
    worker_claim = SpecialistAgent(AgentRole.FACT, MockClaimGenerator()).run(
        "What did the source say?", [chunk]
    )
    memory = build_memory([worker_claim])
    decision = review_claims([worker_claim], [chunk], memory.records)[0]
    assert decision.recommended_action == CriticAction.KEEP
    assert "stated_uncertainty" in decision.issues


def test_config_rejects_unimplemented_automatic_correction() -> None:
    with pytest.raises(ValueError, match="not implemented"):
        CriticConfig.from_mapping({"correction_loop": True})
    with pytest.raises(ValidationError, match="only kept claims"):
        CriticResult(claim_id="a", supported=True, repair_required=True,
                     recommended_action="revise")
