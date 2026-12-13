"""Evidence-preserving Executive aggregation with heuristic Bayesian fusion.

The result is a ranked, extractive synthesis, not an implemented BNE solver or
a calibrated probability of correctness.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, log
from typing import Mapping, Sequence

from eviroute.schemas import (
    ClaimStatus, CriticAction, CriticResult, EvidenceChunk, FinalAnswer, MemoryRecord,
    SpecialistClaim, WorkerRole,
)


@dataclass(frozen=True)
class ExecutiveConfig:
    method: str = "bayesian_reliability_fusion"
    prior_probability: float = 0.5
    default_role_reliability: float = 0.7
    minimum_posterior: float = 0.5
    max_claim_groups: int = 3
    bne_solver_enabled: bool = False
    normalize_posterior: bool = True

    def __post_init__(self) -> None:
        if self.method != "bayesian_reliability_fusion":
            raise ValueError("only bayesian_reliability_fusion is implemented")
        if not 0 < self.prior_probability < 1:
            raise ValueError("prior_probability must be strictly between 0 and 1")
        if not 0.5 < self.default_role_reliability < 1:
            raise ValueError("default_role_reliability must be strictly between 0.5 and 1")
        if not 0 <= self.minimum_posterior <= 1 or self.max_claim_groups < 1:
            raise ValueError("minimum_posterior must be in [0, 1] and max_claim_groups positive")
        if self.bne_solver_enabled:
            raise ValueError("a Bayesian Nash Equilibrium solver is not implemented")
        if not self.normalize_posterior:
            raise ValueError("posterior normalization is required")

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> ExecutiveConfig:
        keys = {name for name in cls.__dataclass_fields__}
        return cls(**{key: values[key] for key in keys if key in values})


@dataclass(frozen=True)
class CandidateScore:
    memory_id: str
    posterior: float
    approved_claim_ids: tuple[str, ...]
    supporting_chunk_ids: tuple[str, ...]


@dataclass(frozen=True)
class ExecutiveResult:
    final_answer: FinalAnswer
    candidates: tuple[CandidateScore, ...]
    excluded_claim_ids: tuple[str, ...]


def _logit(value: float) -> float:
    return log(value / (1 - value))


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1 / (1 + exp(-value))
    positive_odds = exp(value)
    return positive_odds / (1 + positive_odds)


def _validate_inputs(
    claims: Sequence[SpecialistClaim], memories: Sequence[MemoryRecord],
    critic_results: Sequence[CriticResult], chunks: Sequence[EvidenceChunk],
) -> tuple[dict[str, SpecialistClaim], dict[str, CriticResult], dict[str, EvidenceChunk]]:
    by_claim = {claim.claim_id: claim for claim in claims}
    by_critic = {result.claim_id: result for result in critic_results}
    by_chunk = {chunk.chunk_id: chunk for chunk in chunks}
    if len(by_claim) != len(claims) or len(by_critic) != len(critic_results) or len(by_chunk) != len(chunks):
        raise ValueError("claim, Critic, and chunk IDs must be unique")
    if set(by_claim) != set(by_critic):
        raise ValueError("every claim requires exactly one Critic result")
    if any(claim.agent_role.value not in WorkerRole._value2member_map_ for claim in claims):
        raise ValueError("Executive accepts only evidence-worker claims")
    if len({memory.memory_id for memory in memories}) != len(memories):
        raise ValueError("memory IDs must be unique")
    membership = [claim_id for memory in memories for claim_id in memory.claim_ids]
    if len(membership) != len(set(membership)) or set(membership) != set(by_claim):
        raise ValueError("every claim must appear in exactly one Memory record")
    for claim in claims:
        if (by_critic[claim.claim_id].recommended_action == CriticAction.KEEP
                and (claim.status != ClaimStatus.SUPPORTED or not claim.evidence)):
            raise ValueError("Critic kept a claim without supported evidence")
        for ref in claim.evidence:
            chunk = by_chunk.get(ref.chunk_id)
            if (chunk is None or ref.quote not in chunk.text
                    or ref.document_id is not None and ref.document_id != chunk.document_id
                    or ref.page_number is not None and ref.page_number != chunk.page_number):
                if by_critic[claim.claim_id].recommended_action == CriticAction.KEEP:
                    raise ValueError("Critic kept a claim with invalid evidence")
    return by_claim, by_critic, by_chunk


def aggregate_answer(
    claims: Sequence[SpecialistClaim],
    memories: Sequence[MemoryRecord],
    critic_results: Sequence[CriticResult],
    chunks: Sequence[EvidenceChunk],
    trace_id: str,
    config: ExecutiveConfig = ExecutiveConfig(),
) -> ExecutiveResult:
    """Fuse kept claims and emit a cited answer or an explicit abstention."""

    if not trace_id.strip():
        raise ValueError("trace_id must not be empty")
    by_claim, by_critic, by_chunk = _validate_inputs(claims, memories, critic_results, chunks)
    candidates: list[CandidateScore] = []
    approved_by_memory: dict[str, list[SpecialistClaim]] = {}
    for memory in memories:
        # A known conflict blocks the entire group, even if a stale Critic
        # result incorrectly marked one member as kept.
        has_conflict = bool(memory.conflicting_claim_ids) or any(
            by_claim[claim_id].contradictions for claim_id in memory.claim_ids
        )
        approved = ([] if has_conflict else [
            by_claim[claim_id] for claim_id in memory.supporting_claim_ids
            if by_critic[claim_id].recommended_action == CriticAction.KEEP
        ])
        if not approved:
            continue
        best_by_role: dict[WorkerRole, SpecialistClaim] = {}
        for claim in approved:
            role = WorkerRole(claim.agent_role.value)
            if role not in best_by_role or claim.confidence > best_by_role[role].confidence:
                best_by_role[role] = claim
        chunk_roles: dict[str, set[WorkerRole]] = {}
        for role, claim in best_by_role.items():
            for ref in claim.evidence:
                chunk_roles.setdefault(ref.chunk_id, set()).add(role)
        log_odds = _logit(config.prior_probability)
        for role, claim in best_by_role.items():
            reliability = memory.agent_reliability.get(role, config.default_role_reliability)
            if not 0.5 < reliability < 1:
                raise ValueError("role reliability must be strictly between 0.5 and 1")
            overlap = max(len(chunk_roles[ref.chunk_id]) for ref in claim.evidence)
            log_odds += claim.confidence * _logit(reliability) / overlap
        posterior = _sigmoid(log_odds)
        chunk_ids = tuple(dict.fromkeys(ref.chunk_id for claim in approved for ref in claim.evidence))
        candidates.append(CandidateScore(memory.memory_id, posterior,
                                         tuple(claim.claim_id for claim in approved), chunk_ids))
        approved_by_memory[memory.memory_id] = approved

    ranked = sorted(candidates, key=lambda candidate: (-candidate.posterior, candidate.memory_id))
    chosen = [candidate for candidate in ranked if candidate.posterior >= config.minimum_posterior]
    chosen = chosen[:config.max_claim_groups]
    excluded = tuple(claim.claim_id for claim in claims if all(
        claim.claim_id not in candidate.approved_claim_ids for candidate in chosen
    ))
    if not chosen:
        answer = FinalAnswer(
            answer="Insufficient verified evidence to answer.", confidence=0.0, abstained=True,
            uncertainties=["No claim passed Executive selection after Critic review."],
            trace_id=trace_id,
        )
        return ExecutiveResult(answer, tuple(ranked), excluded)

    lines: list[str] = []
    supporting_claim_ids: list[str] = []
    supporting_chunk_ids: list[str] = []
    uncertainties = ["Heuristic fusion score is not calibrated as answer accuracy."]
    for candidate in chosen:
        approved = approved_by_memory[candidate.memory_id]
        representative = approved[0]
        refs = []
        for chunk_id in candidate.supporting_chunk_ids:
            chunk = by_chunk[chunk_id]
            page = f", p.{chunk.page_number}" if chunk.page_number is not None else ""
            refs.append(f"{chunk.document_id}:{chunk_id}{page}")
        lines.append(f"{representative.claim} [{'; '.join(refs)}]")
        supporting_claim_ids.extend(candidate.approved_claim_ids)
        supporting_chunk_ids.extend(candidate.supporting_chunk_ids)
        for claim in approved:
            if claim.uncertainty:
                uncertainties.append(f"{claim.claim_id}: {claim.uncertainty}")
    answer = FinalAnswer(
        answer="\n".join(lines), confidence=min(candidate.posterior for candidate in chosen),
        supporting_claim_ids=list(dict.fromkeys(supporting_claim_ids)),
        supporting_chunk_ids=list(dict.fromkeys(supporting_chunk_ids)),
        uncertainties=uncertainties, trace_id=trace_id,
    )
    return ExecutiveResult(answer, tuple(ranked), excluded)
