"""Conservative one-pass claim review after Memory.

The default verifier recognizes extractive claims only. A citation existing in
a chunk does not, by itself, establish that a broader claim follows from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Protocol, Sequence

from eviroute.schemas import (
    ClaimStatus, CriticAction, CriticResult, EvidenceChunk, EvidenceRef,
    MemoryRecord, SpecialistClaim, WorkerRole,
)


class SupportVerdict(str, Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


class SupportVerifier(Protocol):
    def assess(self, claim: SpecialistClaim, evidence: Sequence[EvidenceRef]) -> SupportVerdict:
        """Judge whether the cited excerpts support the claim's meaning."""


class ExactQuoteVerifier:
    """Confirm only direct quotations and the local mock's extractive template."""

    def assess(self, claim: SpecialistClaim, evidence: Sequence[EvidenceRef]) -> SupportVerdict:
        assertion = claim.claim.strip().casefold()
        quotes = {ref.quote.strip().casefold() for ref in evidence}
        mock_prefix = "the source excerpt states: "
        if assertion in quotes or (assertion.startswith(mock_prefix)
                                   and assertion.removeprefix(mock_prefix) in quotes):
            return SupportVerdict.SUPPORTED
        return SupportVerdict.UNKNOWN


@dataclass(frozen=True)
class CriticConfig:
    enabled: bool = True
    require_evidence_for_claims: bool = True
    minimum_memory_probability: float | None = None
    correction_loop: bool = False

    def __post_init__(self) -> None:
        if self.minimum_memory_probability is not None and not 0 <= self.minimum_memory_probability <= 1:
            raise ValueError("minimum_memory_probability must be in [0, 1]")
        if self.correction_loop:
            raise ValueError("automatic correction is not implemented in the one-pass Critic")

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> CriticConfig:
        keys = {name for name in cls.__dataclass_fields__}
        return cls(**{key: values[key] for key in keys if key in values})


def review_claims(
    claims: Sequence[SpecialistClaim],
    chunks: Sequence[EvidenceChunk],
    memories: Sequence[MemoryRecord] = (),
    verifier: SupportVerifier | None = None,
    config: CriticConfig = CriticConfig(),
) -> list[CriticResult]:
    """Return keep, revise, or reject decisions without modifying claims."""

    if not config.enabled:
        return []
    by_id = {claim.claim_id: claim for claim in claims}
    by_chunk = {chunk.chunk_id: chunk for chunk in chunks}
    if len(by_id) != len(claims) or len(by_chunk) != len(chunks):
        raise ValueError("claim and chunk IDs must be unique")
    if any(claim.agent_role.value not in WorkerRole._value2member_map_ for claim in claims):
        raise ValueError("Critic accepts only evidence-worker claims")
    if any(claim_id not in by_id for memory in memories for claim_id in memory.claim_ids):
        raise ValueError("Memory references a claim outside this review")
    if len({memory.memory_id for memory in memories}) != len(memories):
        raise ValueError("memory IDs must be unique")
    verifier = verifier or ExactQuoteVerifier()

    conflicts = {claim.claim_id: set(claim.contradictions) for claim in claims}
    for claim in claims:
        for other_id in claim.contradictions:
            if other_id in conflicts:
                conflicts[other_id].add(claim.claim_id)
    memory_by_claim: dict[str, MemoryRecord] = {}
    for memory in memories:
        for claim_id in memory.claim_ids:
            if claim_id in memory_by_claim:
                raise ValueError("a claim cannot belong to multiple Memory records")
            memory_by_claim[claim_id] = memory

    decisions: list[CriticResult] = []
    for claim in claims:
        issues: list[str] = []
        fatal = False
        valid_refs: list[EvidenceRef] = []
        for ref in claim.evidence:
            chunk = by_chunk.get(ref.chunk_id)
            if chunk is None:
                issues.append(f"unknown_chunk:{ref.chunk_id}")
                fatal = True
            elif ref.quote not in chunk.text:
                issues.append(f"quote_not_in_chunk:{ref.chunk_id}")
                fatal = True
            elif ref.document_id is not None and ref.document_id != chunk.document_id:
                issues.append(f"source_mismatch:{ref.chunk_id}")
                fatal = True
            elif ref.page_number is not None and ref.page_number != chunk.page_number:
                issues.append(f"page_mismatch:{ref.chunk_id}")
                fatal = True
            else:
                valid_refs.append(ref)
        if not claim.evidence and config.require_evidence_for_claims:
            issues.append("missing_evidence")
            fatal = True
        if claim.status == ClaimStatus.UNSUPPORTED:
            issues.append("worker_marked_unsupported")
            fatal = True
        elif claim.status == ClaimStatus.DISPUTED:
            issues.append("worker_marked_disputed")
        unknown_conflicts = sorted(conflicts[claim.claim_id] - by_id.keys())
        if unknown_conflicts:
            issues.extend(f"unknown_contradiction:{other_id}" for other_id in unknown_conflicts)
            fatal = True
        elif conflicts[claim.claim_id]:
            issues.append("explicit_contradiction")
        memory = memory_by_claim.get(claim.claim_id)
        if memory is not None:
            if memory.conflicting_claim_ids:
                issues.append("memory_conflict")
            if (config.minimum_memory_probability is not None
                    and memory.truth_probability < config.minimum_memory_probability):
                issues.append("low_memory_probability")
        if claim.uncertainty:
            issues.append("stated_uncertainty")

        if not fatal and valid_refs:
            verdict = SupportVerdict(verifier.assess(claim, valid_refs))
            if verdict == SupportVerdict.UNSUPPORTED:
                issues.append("meaning_not_supported_by_evidence")
                fatal = True
            elif verdict == SupportVerdict.UNKNOWN:
                issues.append("semantic_support_unverified")
        if fatal:
            action = CriticAction.REJECT
        elif any(issue in issues for issue in (
            "worker_marked_disputed", "explicit_contradiction", "memory_conflict",
            "low_memory_probability", "semantic_support_unverified",
        )):
            action = CriticAction.REVISE
        else:
            action = CriticAction.KEEP
        decisions.append(CriticResult(
            claim_id=claim.claim_id,
            supported=action == CriticAction.KEEP,
            issues=list(dict.fromkeys(issues)),
            repair_required=action == CriticAction.REVISE,
            recommended_action=action,
        ))
    return decisions
