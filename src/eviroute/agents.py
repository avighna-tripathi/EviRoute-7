"""Role-specific specialist calls with a shared, replaceable claim generator.

The deterministic generator is for contract tests and CPU-safe demonstrations.
It extracts a quote; it does not answer the user's question or estimate truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Protocol, Sequence

from pydantic import Field

from eviroute.routing import RoutingResult
from eviroute.schemas import (
    AgentRole, ClaimStatus, EvidenceChunk, EvidenceRef, Identifier, Probability,
    Record, SpecialistClaim, WorkerRole,
)


ROLE_INSTRUCTIONS: dict[AgentRole, str] = {
    AgentRole.MATH: "Check quantities, equations, units, and numerical derivations. State any missing inputs.",
    AgentRole.LOGIC: "Trace premises and implications. Identify assumptions and invalid inference steps.",
    AgentRole.FACT: "Extract verifiable facts. Keep each fact tied to its exact source wording.",
    AgentRole.CODE: "Analyze code, algorithms, and technical procedures. Distinguish observed code from inferred behavior.",
    AgentRole.SUMMARY: "Synthesize only task-relevant points while retaining their separate citations.",
    AgentRole.MEMORY: "Compare supplied claims, preserve disagreement, and identify repeated or conflicting evidence.",
    AgentRole.CRITIC: "Check citation support, uncertainty, and contradictions; flag claims needing correction.",
}


@dataclass(frozen=True)
class AgentRequest:
    role: AgentRole
    query: str
    instruction: str
    chunks: tuple[EvidenceChunk, ...]


class GeneratedClaim(Record):
    """Backend-neutral output before a stable ID and role are attached."""

    claim: Identifier
    evidence: list[EvidenceRef] = Field(default_factory=list)
    confidence: Probability
    uncertainty: str | None = None
    contradictions: list[Identifier] = Field(default_factory=list)
    status: ClaimStatus


class ClaimGenerator(Protocol):
    def generate(self, request: AgentRequest) -> GeneratedClaim:
        """Return a structured claim using only the provided evidence."""


class MockClaimGenerator:
    """Citation-preserving fixture, not a substitute for specialist inference."""

    def generate(self, request: AgentRequest) -> GeneratedClaim:
        chunk = request.chunks[0]
        quote = chunk.text[:160].strip()
        return GeneratedClaim(
            claim=f"The source excerpt states: {quote}",
            evidence=[EvidenceRef(chunk_id=chunk.chunk_id, document_id=chunk.document_id,
                                  page_number=chunk.page_number, quote=quote)],
            confidence=0.5,
            uncertainty="Mock extraction only; the question and claim have not been reasoned over.",
            status=ClaimStatus.SUPPORTED,
        )


class SpecialistAgent:
    def __init__(self, role: AgentRole, generator: ClaimGenerator) -> None:
        if role not in ROLE_INSTRUCTIONS:
            raise ValueError(f"{role} is not a specialist role")
        self.role = role
        self.generator = generator

    def run(self, query: str, chunks: Sequence[EvidenceChunk]) -> SpecialistClaim:
        if not query.strip():
            raise ValueError("query must not be empty")
        if not chunks:
            raise ValueError("a specialist requires at least one evidence chunk")
        by_id = {chunk.chunk_id: chunk for chunk in chunks}
        if len(by_id) != len(chunks):
            raise ValueError("chunk IDs must be unique")
        request = AgentRequest(self.role, query, ROLE_INSTRUCTIONS[self.role], tuple(chunks))
        generated = GeneratedClaim.model_validate(self.generator.generate(request))
        for ref in generated.evidence:
            chunk = by_id.get(ref.chunk_id)
            if chunk is None or ref.quote not in chunk.text:
                raise ValueError("specialist evidence must quote a supplied chunk")
            if ref.document_id is not None and ref.document_id != chunk.document_id:
                raise ValueError("specialist evidence document ID does not match its chunk")
            if ref.page_number is not None and ref.page_number != chunk.page_number:
                raise ValueError("specialist evidence page number does not match its chunk")
        payload = generated.model_dump_json(exclude_none=True)
        digest = sha256(f"{self.role.value}\0{query}\0{payload}".encode("utf-8")).hexdigest()[:20]
        return SpecialistClaim(claim_id=f"claim-{digest}", agent_role=self.role,
                               **generated.model_dump())


def run_routed_workers(
    query: str,
    chunks: Sequence[EvidenceChunk],
    routing: RoutingResult,
    generator: ClaimGenerator,
) -> list[SpecialistClaim]:
    """Run only selected evidence roles, once per role with all its routed chunks."""

    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    if len(by_id) != len(chunks):
        raise ValueError("chunk IDs must be unique")
    assigned: dict[WorkerRole, list[EvidenceChunk]] = {role: [] for role in WorkerRole}
    for decision in routing.decisions:
        if decision.chunk_id not in by_id:
            raise ValueError("routing decision references an unknown chunk")
        for role in decision.roles:
            assigned[role].append(by_id[decision.chunk_id])
    return [SpecialistAgent(AgentRole(role.value), generator).run(query, selected)
            for role, selected in assigned.items() if selected]
