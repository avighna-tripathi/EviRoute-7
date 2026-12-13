"""Validated records exchanged by EviRoute pipeline stages.

Offsets are zero-based character offsets into the extracted document text;
``end_offset`` is exclusive. Confidence values are estimates in [0, 1].
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Probability = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
Score = Annotated[float, Field(allow_inf_nan=False)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class SourceType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"


class WorkerRole(str, Enum):
    MATH = "math"
    LOGIC = "logic"
    FACT = "fact"
    CODE = "code"
    SUMMARY = "summary"


class AgentRole(str, Enum):
    MATH = "math"
    LOGIC = "logic"
    FACT = "fact"
    CODE = "code"
    SUMMARY = "summary"
    MEMORY = "memory"
    CRITIC = "critic"
    EXECUTIVE = "executive"


class ClaimStatus(str, Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    DISPUTED = "disputed"


class RouteReason(str, Enum):
    ABOVE_PERCENTILE_THRESHOLD = "above_percentile_threshold"
    TOP_K_FALLBACK = "top_k_fallback"
    FIXED_TOP_K = "fixed_top_k"
    FULL_CONTEXT = "full_context"
    BELOW_THRESHOLD = "below_threshold"


class CriticAction(str, Enum):
    KEEP = "keep"
    REVISE = "revise"
    REJECT = "reject"


class Document(Record):
    document_id: Identifier
    source_name: Identifier
    source_type: SourceType
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunks: list[Identifier] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique_chunks(self) -> Document:
        if len(self.chunks) != len(set(self.chunks)):
            raise ValueError("document chunk IDs must be unique")
        return self


class EvidenceChunk(Record):
    chunk_id: Identifier
    document_id: Identifier
    page_number: int | None = Field(default=None, ge=1)
    start_offset: int = Field(ge=0)
    end_offset: int = Field(gt=0)
    text: Identifier
    embedding_ref: Identifier | None = None

    @model_validator(mode="after")
    def valid_span(self) -> EvidenceChunk:
        if self.end_offset <= self.start_offset:
            raise ValueError("end_offset must exceed start_offset")
        return self


class RoutingDecision(Record):
    chunk_id: Identifier
    affinity: Score
    adaptive_threshold: Score
    selected: bool
    roles: list[WorkerRole] = Field(default_factory=list)
    role_affinities: dict[WorkerRole, Score] = Field(default_factory=dict)
    route_reason: RouteReason

    @model_validator(mode="after")
    def consistent_selection(self) -> RoutingDecision:
        if len(self.roles) != len(set(self.roles)):
            raise ValueError("routing roles must be unique")
        if not set(self.roles) <= set(self.role_affinities) and self.role_affinities:
            raise ValueError("selected roles must have recorded affinities")
        if self.selected != bool(self.roles):
            raise ValueError("selected routes must have roles; unselected routes must not")
        if self.route_reason == RouteReason.BELOW_THRESHOLD and self.selected:
            raise ValueError("below-threshold routes cannot be selected")
        if self.route_reason != RouteReason.BELOW_THRESHOLD and not self.selected:
            raise ValueError("a threshold or fallback route must be selected")
        if self.route_reason == RouteReason.ABOVE_PERCENTILE_THRESHOLD and self.affinity < self.adaptive_threshold:
            raise ValueError("threshold route affinity is below its threshold")
        return self


class EvidenceRef(Record):
    chunk_id: Identifier
    quote: Identifier
    document_id: Identifier | None = None
    page_number: int | None = Field(default=None, ge=1)


class SpecialistClaim(Record):
    claim_id: Identifier
    agent_role: AgentRole
    claim: Identifier
    evidence: list[EvidenceRef] = Field(default_factory=list)
    confidence: Probability
    uncertainty: str | None = None
    contradictions: list[Identifier] = Field(default_factory=list)
    status: ClaimStatus

    @model_validator(mode="after")
    def consistent_support(self) -> SpecialistClaim:
        if self.agent_role == AgentRole.EXECUTIVE:
            raise ValueError("the executive produces final answers, not specialist claims")
        if self.status == ClaimStatus.SUPPORTED and not self.evidence:
            raise ValueError("supported claims require evidence")
        if self.status == ClaimStatus.UNSUPPORTED and self.evidence:
            raise ValueError("unsupported claims cannot cite evidence")
        if self.claim_id in self.contradictions:
            raise ValueError("a claim cannot contradict itself")
        if len(self.contradictions) != len(set(self.contradictions)):
            raise ValueError("contradiction IDs must be unique")
        return self


class MemoryRecord(Record):
    memory_id: Identifier
    claim_ids: list[Identifier] = Field(min_length=1)
    canonical_claim: Identifier
    supporting_claim_ids: list[Identifier] = Field(default_factory=list)
    conflicting_claim_ids: list[Identifier] = Field(default_factory=list)
    truth_probability: Probability
    agent_reliability: dict[WorkerRole, Probability] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_claim_links(self) -> MemoryRecord:
        groups = (self.claim_ids, self.supporting_claim_ids, self.conflicting_claim_ids)
        if any(len(group) != len(set(group)) for group in groups):
            raise ValueError("claim IDs in each memory group must be unique")
        known = set(self.claim_ids)
        support = set(self.supporting_claim_ids)
        conflict = set(self.conflicting_claim_ids)
        if not support <= known or not conflict <= known:
            raise ValueError("supporting and conflicting claims must belong to claim_ids")
        if support & conflict:
            raise ValueError("a claim cannot both support and conflict")
        return self


class CriticResult(Record):
    claim_id: Identifier
    supported: bool
    issues: list[Identifier] = Field(default_factory=list)
    repair_required: bool
    recommended_action: CriticAction

    @model_validator(mode="after")
    def valid_action(self) -> CriticResult:
        if self.recommended_action == CriticAction.KEEP and (not self.supported or self.repair_required):
            raise ValueError("keep requires a supported claim with no repair")
        if self.recommended_action == CriticAction.REVISE and not self.repair_required:
            raise ValueError("revise requires repair_required")
        if self.recommended_action != CriticAction.KEEP and self.supported:
            raise ValueError("only kept claims can be marked supported")
        if self.recommended_action == CriticAction.REJECT and self.repair_required:
            raise ValueError("rejected claims cannot be marked for revision")
        return self


class FinalAnswer(Record):
    answer: Identifier
    confidence: Probability
    abstained: bool = False
    supporting_claim_ids: list[Identifier] = Field(default_factory=list)
    supporting_chunk_ids: list[Identifier] = Field(default_factory=list)
    uncertainties: list[Identifier] = Field(default_factory=list)
    trace_id: Identifier

    @model_validator(mode="after")
    def evidence_or_uncertainty(self) -> FinalAnswer:
        if self.abstained and (self.supporting_claim_ids or self.supporting_chunk_ids):
            raise ValueError("abstained answers cannot cite supporting claims or chunks")
        if len(self.supporting_claim_ids) != len(set(self.supporting_claim_ids)):
            raise ValueError("supporting claim IDs must be unique")
        if len(self.supporting_chunk_ids) != len(set(self.supporting_chunk_ids)):
            raise ValueError("supporting chunk IDs must be unique")
        if bool(self.supporting_claim_ids) != bool(self.supporting_chunk_ids):
            raise ValueError("supporting claims and chunks must be supplied together")
        if not self.supporting_claim_ids and not self.uncertainties:
            raise ValueError("an answer without evidence must state uncertainty")
        return self


class TraceEvent(Record):
    stage: Identifier
    status: Identifier
    started_at: datetime
    ended_at: datetime
    input_ids: list[Identifier] = Field(default_factory=list)
    output_ids: list[Identifier] = Field(default_factory=list)
    error: str | None = None

    @model_validator(mode="after")
    def valid_times(self) -> TraceEvent:
        if self.started_at.tzinfo is None or self.ended_at.tzinfo is None:
            raise ValueError("trace timestamps must include a timezone")
        if self.ended_at < self.started_at:
            raise ValueError("trace event cannot end before it starts")
        return self


class ExecutionTrace(Record):
    trace_id: Identifier
    query: Identifier
    document_ids: list[Identifier] = Field(default_factory=list)
    events: list[TraceEvent] = Field(default_factory=list)
    config_snapshot: dict[str, Any] = Field(default_factory=dict)


class RunRecord(Record):
    """Completed run with checked references between its records."""

    documents: list[Document] = Field(min_length=1)
    chunks: list[EvidenceChunk]
    routes: list[RoutingDecision]
    claims: list[SpecialistClaim]
    memories: list[MemoryRecord] = Field(default_factory=list)
    critic_results: list[CriticResult] = Field(default_factory=list)
    final_answer: FinalAnswer
    trace: ExecutionTrace

    @model_validator(mode="after")
    def valid_provenance(self) -> RunRecord:
        def indexed(items: list[Any], field: str) -> dict[str, Any]:
            result = {getattr(item, field): item for item in items}
            if len(result) != len(items):
                raise ValueError(f"duplicate {field} in run")
            return result

        documents = indexed(self.documents, "document_id")
        chunks = indexed(self.chunks, "chunk_id")
        indexed(self.routes, "chunk_id")
        claims = indexed(self.claims, "claim_id")
        indexed(self.memories, "memory_id")
        indexed(self.critic_results, "claim_id")
        if set(self.trace.document_ids) != set(documents):
            raise ValueError("trace document IDs must match the run documents")
        if self.final_answer.trace_id != self.trace.trace_id:
            raise ValueError("final answer trace ID must match the run trace")
        for document in self.documents:
            if any(chunk_id not in chunks or chunks[chunk_id].document_id != document.document_id
                   for chunk_id in document.chunks):
                raise ValueError("document chunk references must resolve to its own chunks")
        if {chunk.chunk_id for chunk in self.chunks} != {
            chunk_id for document in self.documents for chunk_id in document.chunks
        }:
            raise ValueError("every run chunk must appear in exactly one document")
        if any(route.chunk_id not in chunks for route in self.routes):
            raise ValueError("routing decisions must reference run chunks")
        for claim in self.claims:
            if any(ref.chunk_id not in chunks or ref.quote not in chunks[ref.chunk_id].text
                   for ref in claim.evidence):
                raise ValueError("claim evidence must quote a run chunk")
            if any(ref.document_id is not None and ref.document_id != chunks[ref.chunk_id].document_id
                   or ref.page_number is not None and ref.page_number != chunks[ref.chunk_id].page_number
                   for ref in claim.evidence):
                raise ValueError("claim evidence source metadata must match its chunk")
            if any(claim_id not in claims for claim_id in claim.contradictions):
                raise ValueError("contradictions must reference run claims")
        for memory in self.memories:
            if any(claim_id not in claims for claim_id in memory.claim_ids):
                raise ValueError("memory must reference run claims")
        if any(result.claim_id not in claims for result in self.critic_results):
            raise ValueError("critic results must reference run claims")
        if any(claim_id not in claims for claim_id in self.final_answer.supporting_claim_ids):
            raise ValueError("final answer must reference run claims")
        critic_by_claim = {result.claim_id: result for result in self.critic_results}
        if any(claim_id in critic_by_claim and critic_by_claim[claim_id].recommended_action != CriticAction.KEEP
               for claim_id in self.final_answer.supporting_claim_ids):
            raise ValueError("final answer cannot cite a claim rejected or held by Critic")
        if any(chunk_id not in chunks for chunk_id in self.final_answer.supporting_chunk_ids):
            raise ValueError("final answer must reference run chunks")
        cited_by_claims = {
            ref.chunk_id
            for claim_id in self.final_answer.supporting_claim_ids
            for ref in claims[claim_id].evidence
        }
        if not set(self.final_answer.supporting_chunk_ids) <= cited_by_claims:
            raise ValueError("final answer chunks must be cited by its supporting claims")
        return self
