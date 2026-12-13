import pytest

from eviroute.memory import MemoryConfig, build_memory
from eviroute.schemas import SpecialistClaim, WorkerRole


def claim(claim_id: str, role: str, text: str, *, confidence: float = .9,
          contradictions: list[str] | None = None) -> SpecialistClaim:
    return SpecialistClaim(claim_id=claim_id, agent_role=role, claim=text,
                           evidence=[{"chunk_id": f"chunk-{claim_id}", "quote": text}],
                           confidence=confidence, status="supported",
                           contradictions=contradictions or [])


def test_memory_preserves_support_conflict_and_reliability() -> None:
    claims = [
        claim("a", "fact", "The result is 82%.", contradictions=["c"]),
        claim("b", "summary", "the result is 82%", contradictions=["c"]),
        claim("c", "logic", "The result is 72%."),
    ]
    # Case and punctuation variants are grouped; opposition stays explicit.
    result = build_memory(claims)
    assert len(result.records) == 1
    record = result.records[0]
    assert set(record.claim_ids) == {"a", "b", "c"}
    assert set(record.supporting_claim_ids) | set(record.conflicting_claim_ids) <= set(record.claim_ids)
    assert record.supporting_claim_ids and record.conflicting_claim_ids
    assert 0 < record.truth_probability < 1
    assert result.iterations > 0
    assert set(result.agent_reliability) == {WorkerRole.FACT, WorkerRole.SUMMARY, WorkerRole.LOGIC}
    assert record.agent_reliability


def test_exact_repeats_group_without_inventing_disagreement() -> None:
    claims = [claim("a", "fact", "The result is 82%."),
              claim("b", "summary", "  the result is 82% "),
              claim("c", "logic", "The result is 72%.")]
    result = build_memory(claims)
    assert len(result.records) == 2
    repeated = next(record for record in result.records if "a" in record.claim_ids)
    assert repeated.claim_ids == ["a", "b"]
    assert repeated.supporting_claim_ids == ["a", "b"]
    assert repeated.conflicting_claim_ids == []


def test_worker_supporting_both_sides_abstains_from_truth_vote() -> None:
    result = build_memory([
        claim("a", "fact", "Answer A", contradictions=["b"]),
        claim("b", "fact", "Answer B"),
        claim("c", "summary", "Answer A"),
    ])
    record = result.records[0]
    assert set(record.claim_ids) == {"a", "b", "c"}
    assert record.conflicting_claim_ids == ["b"]
    assert WorkerRole.FACT not in result.agent_reliability
    assert WorkerRole.SUMMARY in result.agent_reliability


def test_memory_rejects_broken_contradiction_links_and_downstream_claims() -> None:
    with pytest.raises(ValueError, match="supplied claims"):
        build_memory([claim("a", "fact", "A", contradictions=["missing"])])
    with pytest.raises(ValueError, match="identical assertions"):
        build_memory([claim("a", "fact", "A", contradictions=["b"]),
                      claim("b", "logic", "a")])
    with pytest.raises(ValueError, match="evidence-worker"):
        build_memory([claim("a", "critic", "A")])


def test_memory_config_rejects_unidentifiable_reliability_prior() -> None:
    with pytest.raises(ValueError, match="role_prior"):
        MemoryConfig(role_prior=.5)
    config = MemoryConfig.from_mapping({"role_priors": {"fact": .8}, "method": "dawid_skene_style"})
    assert config.role_priors[WorkerRole.FACT] == .8
