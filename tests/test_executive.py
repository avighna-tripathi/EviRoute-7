import pytest
from pydantic import ValidationError

from eviroute.critic import review_claims
from eviroute.executive import ExecutiveConfig, aggregate_answer
from eviroute.memory import build_memory
from eviroute.schemas import (
    CriticResult, Document, EvidenceChunk, ExecutionTrace, MemoryRecord,
    RunRecord, SpecialistClaim,
)


def chunk(chunk_id: str = "c1") -> EvidenceChunk:
    return EvidenceChunk(chunk_id=chunk_id, document_id="paper", page_number=2,
                         start_offset=0, end_offset=16, text="Example evidence")


def claim(claim_id: str, role: str, chunk_id: str = "c1") -> SpecialistClaim:
    return SpecialistClaim(claim_id=claim_id, agent_role=role, claim="Example evidence",
                           evidence=[{"chunk_id": chunk_id, "document_id": "paper",
                                      "page_number": 2, "quote": "Example evidence"}],
                           confidence=.8, status="supported")


def test_executive_emits_cited_answer_that_passes_run_validation() -> None:
    evidence = chunk()
    worker_claim = claim("a", "fact")
    memory = build_memory([worker_claim])
    critic = review_claims([worker_claim], [evidence], memory.records)
    result = aggregate_answer([worker_claim], memory.records, critic, [evidence], "trace-1")
    answer = result.final_answer
    assert answer.supporting_claim_ids == ["a"]
    assert answer.supporting_chunk_ids == ["c1"]
    assert "paper:c1, p.2" in answer.answer
    assert answer.uncertainties
    assert 0 < answer.confidence < 1
    document = Document(document_id="paper", source_name="paper.txt", source_type="txt", chunks=["c1"])
    trace = ExecutionTrace(trace_id="trace-1", query="What is in the source?", document_ids=["paper"])
    run = RunRecord(documents=[document], chunks=[evidence], routes=[], claims=[worker_claim],
                    memories=list(memory.records), critic_results=critic,
                    final_answer=answer, trace=trace)
    assert run.final_answer.trace_id == trace.trace_id
    held = CriticResult(claim_id="a", supported=False, repair_required=True,
                        recommended_action="revise")
    with pytest.raises(ValidationError, match="cannot cite"):
        RunRecord(documents=[document], chunks=[evidence], routes=[], claims=[worker_claim],
                  memories=list(memory.records), critic_results=[held],
                  final_answer=answer, trace=trace)


def test_shared_chunk_is_discounted_relative_to_independent_chunks() -> None:
    claims = [claim("a", "fact"), claim("b", "summary")]
    memory = MemoryRecord(memory_id="m", claim_ids=["a", "b"],
                          canonical_claim="Example evidence", supporting_claim_ids=["a", "b"],
                          truth_probability=.8, agent_reliability={"fact": .7, "summary": .7})
    critics = review_claims(claims, [chunk()], [memory])
    shared = aggregate_answer(claims, [memory], critics, [chunk()], "t").final_answer.confidence
    independent_claims = [claim("a", "fact"), claim("b", "summary", "c2")]
    independent_critics = review_claims(independent_claims, [chunk(), chunk("c2")], [memory])
    independent = aggregate_answer(independent_claims, [memory], independent_critics,
                                   [chunk(), chunk("c2")], "t").final_answer.confidence
    assert independent > shared


def test_no_kept_claims_abstains_and_exposes_exclusions() -> None:
    worker_claim = claim("a", "fact")
    memory = build_memory([worker_claim])
    critic = [CriticResult(claim_id="a", supported=False, repair_required=True,
                           recommended_action="revise", issues=["semantic_support_unverified"])]
    result = aggregate_answer([worker_claim], memory.records, critic, [chunk()], "t")
    assert result.final_answer.supporting_claim_ids == []
    assert result.final_answer.confidence == 0
    assert "Insufficient" in result.final_answer.answer
    assert result.excluded_claim_ids == ("a",)


def test_executive_rejects_missing_critic_result_and_unimplemented_bne() -> None:
    worker_claim = claim("a", "fact")
    memory = build_memory([worker_claim])
    with pytest.raises(ValueError, match="Critic result"):
        aggregate_answer([worker_claim], memory.records, [], [chunk()], "t")
    with pytest.raises(ValueError, match="Bayesian Nash"):
        ExecutiveConfig.from_mapping({"bne_solver_enabled": True})
