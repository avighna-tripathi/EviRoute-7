from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from eviroute.schemas import (
    ClaimStatus,
    CriticResult,
    Document,
    EvidenceChunk,
    EvidenceRef,
    ExecutionTrace,
    FinalAnswer,
    MemoryRecord,
    RoutingDecision,
    RunRecord,
    SpecialistClaim,
    TraceEvent,
)


def test_evidence_links_survive_json_round_trip() -> None:
    document = Document(document_id="doc-1", source_name="paper.pdf", source_type="pdf", chunks=["chunk-1"])
    chunk = EvidenceChunk(chunk_id="chunk-1", document_id=document.document_id, page_number=2,
                          start_offset=10, end_offset=31, text="a cited research finding")
    route = RoutingDecision(chunk_id=chunk.chunk_id, affinity=.82, adaptive_threshold=.75,
                            selected=True, roles=["fact"], route_reason="above_percentile_threshold")
    claim = SpecialistClaim(claim_id="claim-1", agent_role="fact", claim="A finding exists",
                            evidence=[{"chunk_id": chunk.chunk_id, "quote": "research finding"}],
                            confidence=.8, status=ClaimStatus.SUPPORTED)
    memory = MemoryRecord(memory_id="mem-1", claim_ids=[claim.claim_id], canonical_claim=claim.claim,
                          supporting_claim_ids=[claim.claim_id], truth_probability=.8,
                          agent_reliability={"fact": .8})
    critic = CriticResult(claim_id=claim.claim_id, supported=True, repair_required=False,
                          recommended_action="keep")
    answer = FinalAnswer(answer="A finding exists", confidence=.8,
                         supporting_claim_ids=[claim.claim_id], supporting_chunk_ids=[chunk.chunk_id],
                         trace_id="trace-1")
    now = datetime.now(timezone.utc)
    trace = ExecutionTrace(trace_id=answer.trace_id, query="What exists?", document_ids=[document.document_id],
                           events=[TraceEvent(stage="router", status="completed", started_at=now, ended_at=now,
                                              input_ids=[chunk.chunk_id], output_ids=[claim.claim_id])])

    for record in (document, chunk, route, claim, memory, critic, answer, trace):
        assert type(record).model_validate_json(record.model_dump_json()) == record
    run = RunRecord(documents=[document], chunks=[chunk], routes=[route], claims=[claim],
                    memories=[memory], critic_results=[critic], final_answer=answer, trace=trace)
    assert RunRecord.model_validate_json(run.model_dump_json()) == run


def test_run_rejects_broken_evidence_chain() -> None:
    document = Document(document_id="d", source_name="a.txt", source_type="txt", chunks=["c"])
    chunk = EvidenceChunk(chunk_id="c", document_id="d", start_offset=0, end_offset=11, text="source text")
    claim = SpecialistClaim(claim_id="a", agent_role="fact", claim="fact",
                            evidence=[{"chunk_id": "c", "quote": "source"}], confidence=.8, status="supported")
    trace = ExecutionTrace(trace_id="t", query="question", document_ids=["d"])
    answer = FinalAnswer(answer="fact", confidence=.8, supporting_claim_ids=["a"],
                         supporting_chunk_ids=["c"], trace_id="t")
    run = RunRecord(documents=[document], chunks=[chunk], routes=[], claims=[claim],
                    final_answer=answer, trace=trace)
    assert run.final_answer.supporting_chunk_ids == ["c"]
    with pytest.raises(ValidationError):
        RunRecord(documents=[document], chunks=[chunk], routes=[], claims=[claim.model_copy(update={
            "evidence": [EvidenceRef(chunk_id="other", quote="source")]
        })], final_answer=answer, trace=trace)
    with pytest.raises(ValidationError):
        RunRecord(documents=[document], chunks=[chunk], routes=[], claims=[claim],
                  final_answer=answer.model_copy(update={"supporting_chunk_ids": ["other"]}), trace=trace)


@pytest.mark.parametrize("bad", [
    {"start_offset": 4, "end_offset": 4},
    {"start_offset": -1, "end_offset": 4},
    {"page_number": 0},
])
def test_invalid_chunk_spans_are_rejected(bad: dict) -> None:
    data = dict(chunk_id="c", document_id="d", text="text", start_offset=0, end_offset=4)
    data.update(bad)
    with pytest.raises(ValidationError):
        EvidenceChunk(**data)


def test_unsupported_claim_and_uncited_answer_rules() -> None:
    with pytest.raises(ValidationError):
        SpecialistClaim(claim_id="c", agent_role="fact", claim="claim", confidence=.8, status="supported")
    SpecialistClaim(claim_id="c", agent_role="fact", claim="claim", confidence=.8, status="unsupported")
    with pytest.raises(ValidationError):
        FinalAnswer(answer="guess", confidence=.2, trace_id="t")
    FinalAnswer(answer="I cannot determine this", confidence=.2, trace_id="t", uncertainties=["No evidence"])


def test_memory_cannot_lose_or_misclassify_conflicting_claims() -> None:
    with pytest.raises(ValidationError):
        MemoryRecord(memory_id="m", claim_ids=["a"], canonical_claim="claim", truth_probability=.5,
                     conflicting_claim_ids=["b"])
    with pytest.raises(ValidationError):
        MemoryRecord(memory_id="m", claim_ids=["a"], canonical_claim="claim", truth_probability=.5,
                     supporting_claim_ids=["a"], conflicting_claim_ids=["a"])


def test_routing_selection_and_scores_are_consistent() -> None:
    with pytest.raises(ValidationError):
        RoutingDecision(chunk_id="c", affinity=.3, adaptive_threshold=.7, selected=True,
                        roles=["fact"], route_reason="above_percentile_threshold")
    with pytest.raises(ValidationError):
        RoutingDecision(chunk_id="c", affinity=.3, adaptive_threshold=.7, selected=False,
                        roles=["fact"], route_reason="below_threshold")
    RoutingDecision(chunk_id="c", affinity=.3, adaptive_threshold=.7, selected=True,
                    roles=["fact"], route_reason="top_k_fallback")


def test_confidence_rejects_out_of_range_and_nan() -> None:
    for confidence in (-.1, 1.1, float("nan")):
        with pytest.raises(ValidationError):
            SpecialistClaim(claim_id="c", agent_role="fact", claim="claim", confidence=confidence,
                            status="unsupported")
