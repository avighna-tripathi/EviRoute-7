"""Claim grouping and regularized Dawid–Skene-style truth estimation.

Only explicit contradiction links establish opposition. Exact normalized text
establishes equivalence; semantic paraphrase detection is not attempted here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from math import exp, log
import re
from typing import Mapping, Sequence

from eviroute.schemas import ClaimStatus, MemoryRecord, SpecialistClaim, WorkerRole


@dataclass(frozen=True)
class MemoryConfig:
    truth_prior: float = 0.5
    role_prior: float = 0.7
    prior_strength: float = 4.0
    max_iterations: int = 50
    tolerance: float = 1e-6
    role_priors: Mapping[WorkerRole, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0 < self.truth_prior < 1:
            raise ValueError("truth_prior must be strictly between 0 and 1")
        if not 0.5 < self.role_prior < 1:
            raise ValueError("role_prior must be strictly between 0.5 and 1")
        if any(not 0.5 < value < 1 for value in self.role_priors.values()):
            raise ValueError("role priors must be strictly between 0.5 and 1")
        if self.prior_strength <= 0 or self.max_iterations < 1 or self.tolerance <= 0:
            raise ValueError("prior strength, iterations, and tolerance must be positive")

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> MemoryConfig:
        keys = {name for name in cls.__dataclass_fields__}
        settings = {key: values[key] for key in keys if key in values}
        if "role_priors" in settings:
            settings["role_priors"] = {
                WorkerRole(role): float(value)
                for role, value in settings["role_priors"].items()
            }
        return cls(**settings)


@dataclass(frozen=True)
class MemoryResult:
    records: tuple[MemoryRecord, ...]
    agent_reliability: Mapping[WorkerRole, float]
    iterations: int
    converged: bool
    config: MemoryConfig


def _normalized(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def _posterior(votes: Mapping[WorkerRole, tuple[int, float]],
               reliability: Mapping[WorkerRole, float], prior: float) -> float:
    odds = log(prior / (1 - prior))
    for role, (vote, confidence) in votes.items():
        accuracy = reliability[role]
        odds += vote * confidence * log(accuracy / (1 - accuracy))
    return 1 / (1 + exp(-odds))


def build_memory(claims: Sequence[SpecialistClaim], config: MemoryConfig = MemoryConfig()) -> MemoryResult:
    """Group worker claims, keep disagreement, and estimate tentative truth.

    A worker gets one vote per group: support for the canonical assertion,
    opposition when it supports a directly contradictory assertion, or abstain.
    Votes are weighted by claim confidence. Reliability uses regularized EM
    across groups and should not be read as ground-truth accuracy.
    """

    if not claims:
        return MemoryResult((), {}, 0, True, config)
    by_id = {claim.claim_id: claim for claim in claims}
    input_order = {claim.claim_id: index for index, claim in enumerate(claims)}
    if len(by_id) != len(claims):
        raise ValueError("claim IDs must be unique")
    if any(claim.agent_role.value not in WorkerRole._value2member_map_ for claim in claims):
        raise ValueError("Memory accepts only the five evidence-worker roles")
    if any(ref not in by_id for claim in claims for ref in claim.contradictions):
        raise ValueError("contradictions must reference supplied claims")

    keys = {claim.claim_id: _normalized(claim.claim) for claim in claims}
    members: dict[str, list[SpecialistClaim]] = {}
    for claim in claims:
        members.setdefault(keys[claim.claim_id], []).append(claim)
    parent = {key: key for key in members}

    def find(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    edges: set[frozenset[str]] = set()
    for claim in claims:
        source = keys[claim.claim_id]
        for other_id in claim.contradictions:
            target = keys[other_id]
            if source == target:
                raise ValueError("identical assertions cannot contradict each other")
            edges.add(frozenset((source, target)))
            parent[find(target)] = find(source)

    components: dict[str, list[SpecialistClaim]] = {}
    for claim in claims:
        components.setdefault(find(keys[claim.claim_id]), []).append(claim)

    prepared: list[tuple[list[SpecialistClaim], str, set[str], dict[WorkerRole, tuple[int, float]]]] = []
    for component in components.values():
        component_keys = {keys[claim.claim_id] for claim in component}
        def support_weight(key: str) -> float:
            return sum(claim.confidence for claim in members[key]
                       if claim.status == ClaimStatus.SUPPORTED)
        canonical_key = max(component_keys, key=lambda key: (
            support_weight(key), -min(input_order[c.claim_id] for c in members[key])
        ))
        opposing_keys = {next(iter(edge - {canonical_key})) for edge in edges if canonical_key in edge}
        votes: dict[WorkerRole, tuple[int, float]] = {}
        for role in WorkerRole:
            positive = [claim.confidence for claim in component
                        if claim.agent_role.value == role.value and keys[claim.claim_id] == canonical_key
                        and claim.status == ClaimStatus.SUPPORTED]
            negative = [claim.confidence for claim in component
                        if claim.agent_role.value == role.value and keys[claim.claim_id] in opposing_keys
                        and claim.status == ClaimStatus.SUPPORTED]
            if bool(positive) != bool(negative):
                votes[role] = (1, max(positive)) if positive else (-1, max(negative))
        prepared.append((component, canonical_key, opposing_keys, votes))

    participating = {role for _, _, _, votes in prepared for role in votes}
    priors = {role: config.role_priors.get(role, config.role_prior) for role in participating}
    reliability = dict(priors)
    converged = False
    iterations = 0
    for iteration in range(config.max_iterations):
        probabilities = [_posterior(votes, reliability, config.truth_prior)
                         for _, _, _, votes in prepared]
        updated: dict[WorkerRole, float] = {}
        for role in participating:
            numerator = config.prior_strength * priors[role]
            denominator = config.prior_strength
            for probability, (_, _, _, votes) in zip(probabilities, prepared):
                if role in votes:
                    vote, confidence = votes[role]
                    numerator += confidence * (probability if vote == 1 else 1 - probability)
                    denominator += confidence
            updated[role] = min(0.99, max(0.501, numerator / denominator))
        iterations = iteration + 1
        change = max((abs(updated[role] - reliability[role]) for role in participating), default=0)
        reliability = updated
        if change < config.tolerance:
            converged = True
            break

    records: list[MemoryRecord] = []
    for component, canonical_key, opposing_keys, votes in prepared:
        support_ids = [claim.claim_id for claim in component
                       if keys[claim.claim_id] == canonical_key and claim.status == ClaimStatus.SUPPORTED]
        conflict_ids = [claim.claim_id for claim in component
                        if keys[claim.claim_id] in opposing_keys]
        canonical = next(claim.claim for claim in component if keys[claim.claim_id] == canonical_key)
        group_ids = [claim.claim_id for claim in component]
        digest = sha256("\0".join(sorted(group_ids)).encode("utf-8")).hexdigest()[:20]
        records.append(MemoryRecord(
            memory_id=f"memory-{digest}", claim_ids=group_ids, canonical_claim=canonical,
            supporting_claim_ids=support_ids, conflicting_claim_ids=conflict_ids,
            truth_probability=_posterior(votes, reliability, config.truth_prior),
            agent_reliability={role: reliability[role] for role in votes},
        ))
    return MemoryResult(tuple(records), reliability, iterations, converged, config)
