import json
import re
from pathlib import Path

import pytest

from eviroute.agents import SpecialistAgent
from eviroute.gpu_models import (
    TransformersChatBackend, TransformersClaimGenerator, TransformersSupportVerifier,
)
from eviroute.schemas import AgentRole, EvidenceChunk
from eviroute.pipeline import LexicalHashEmbedder, PipelineConfig, run_pipeline


class FixedBackend:
    model_name = "fake-chat-model"

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls = []

    def generate(self, messages, *, max_new_tokens, max_input_tokens):
        self.calls.append((messages, max_new_tokens, max_input_tokens))
        return self.response


class SequenceBackend(FixedBackend):
    def __init__(self, responses: list[str]) -> None:
        super().__init__(responses[0])
        self.responses = iter(responses)

    def generate(self, messages, *, max_new_tokens, max_input_tokens):
        self.calls.append((messages, max_new_tokens, max_input_tokens))
        return next(self.responses)


def chunk() -> EvidenceChunk:
    return EvidenceChunk(chunk_id="c1", document_id="d1", page_number=1,
                         start_offset=0, end_offset=16, text="Example evidence")


def test_shared_backend_returns_a_validated_role_claim() -> None:
    backend = FixedBackend(json.dumps({
        "claim": "Example evidence", "evidence": [{"chunk_id": "c1", "quote": "Example evidence"}],
        "confidence": .7, "uncertainty": None, "contradictions": [], "status": "supported",
    }))
    generator = TransformersClaimGenerator(backend, max_input_tokens=1000)
    claim = SpecialistAgent(AgentRole.FACT, generator).run("What does it say?", [chunk()])
    assert claim.evidence[0].chunk_id == "c1"
    assert claim.agent_role == AgentRole.FACT
    assert "Role: fact" in backend.calls[0][0][1]["content"]
    assert "Example evidence" in backend.calls[0][0][1]["content"]


def test_invalid_model_output_becomes_an_unsupported_claim() -> None:
    generator = TransformersClaimGenerator(FixedBackend("this is not JSON"))
    claim = SpecialistAgent(AgentRole.FACT, generator).run("Question?", [chunk()])
    assert claim.status.value == "unsupported"
    assert claim.evidence == []
    bad_quote = FixedBackend(json.dumps({
        "claim": "Unsupported", "evidence": [{"chunk_id": "c1", "quote": "fabricated"}],
        "confidence": .9, "status": "supported",
    }))
    with pytest.raises(ValueError, match="quote a supplied chunk"):
        SpecialistAgent(AgentRole.FACT, TransformersClaimGenerator(bad_quote)).run("Question?", [chunk()])


def test_generator_repairs_missing_status_and_list_uncertainty_once() -> None:
    bad = json.dumps({"claim": "Example evidence", "evidence": [{"chunk_id": "c1",
                                                           "quote": "Example evidence"}],
                      "confidence": .7, "uncertainty": []})
    good = json.dumps({"claim": "Example evidence", "evidence": [{"chunk_id": "c1",
                                                            "quote": "Example evidence"}],
                       "confidence": .7, "uncertainty": None, "status": "supported"})
    backend = SequenceBackend([bad, good])
    claim = SpecialistAgent(AgentRole.FACT, TransformersClaimGenerator(backend)).run(
        "What does it say?", [chunk()])
    assert claim.status.value == "supported"
    assert len(backend.calls) == 2
    assert "Validation error" in backend.calls[1][0][-1]["content"]


def test_generator_retries_a_claim_that_only_repeats_the_question() -> None:
    evidence = [{"chunk_id": "c1", "quote": "Example evidence"}]
    backend = SequenceBackend([
        json.dumps({"claim": "What does it say?", "evidence": evidence,
                    "confidence": .7, "status": "supported"}),
        json.dumps({"claim": "Example evidence", "evidence": evidence,
                    "confidence": .7, "status": "supported"}),
    ])
    claim = SpecialistAgent(AgentRole.FACT, TransformersClaimGenerator(backend)).run(
        "What does it say?", [chunk()])
    assert claim.claim == "Example evidence"
    assert len(backend.calls) == 2


def test_generator_uses_only_an_extractively_supported_plain_fallback() -> None:
    echoed = json.dumps({"claim": "What does it say?", "evidence": [
        {"chunk_id": "c1", "quote": "Example evidence"}],
        "confidence": .7, "status": "supported"})
    backend = SequenceBackend([echoed, echoed, "Example evidence"])
    claim = SpecialistAgent(AgentRole.FACT, TransformersClaimGenerator(backend)).run(
        "What does it say?", [chunk()])
    assert claim.claim == "Example evidence"
    assert claim.evidence[0].quote == "Example evidence"
    assert claim.confidence == .5
    assert len(backend.calls) == 3

    backend = SequenceBackend([echoed, echoed, "Invented answer"])
    unsupported = SpecialistAgent(AgentRole.FACT, TransformersClaimGenerator(backend)).run(
        "What does it say?", [chunk()])
    assert unsupported.status.value == "unsupported"
    assert unsupported.evidence == []


def test_plain_fallback_cites_exact_source_sentence_for_word_order_change() -> None:
    source = EvidenceChunk(chunk_id="c2", document_id="d1", start_offset=0,
                           end_offset=95,
                           text="The measured latency was 12 ms. Blue is unrelated.")
    echoed = json.dumps({"claim": "What latency was measured?", "evidence": [
        {"chunk_id": "c2", "quote": "The measured latency was 12 ms."}],
        "confidence": .9, "status": "supported"})
    backend = SequenceBackend([echoed, echoed, "The latency measured was 12 ms."])
    claim = SpecialistAgent(AgentRole.FACT, TransformersClaimGenerator(backend)).run(
        "What latency was measured?", [source])
    assert claim.claim == "The latency measured was 12 ms."
    assert claim.evidence[0].quote == "The measured latency was 12 ms."


def test_support_verifier_uses_same_backend_contract() -> None:
    backend = FixedBackend('{"verdict":"supported"}')
    verifier = TransformersSupportVerifier(backend)
    claim = SpecialistAgent(AgentRole.FACT, TransformersClaimGenerator(FixedBackend(json.dumps({
        "claim": "Example evidence", "evidence": [{"chunk_id": "c1", "quote": "Example evidence"}],
        "confidence": .7, "status": "supported",
    })))).run("Question?", [chunk()])
    assert verifier.assess(claim, claim.evidence).value == "supported"
    assert backend.calls[0][1] == 32
    backend.response = '```json\n{"verdict":"unknown"}\n```'
    assert verifier.assess(claim, claim.evidence).value == "unknown"
    backend.response = '{"verdict":"maybe"}'
    assert verifier.assess(claim, claim.evidence).value == "unknown"


def test_backend_is_lazy_without_gpu_download() -> None:
    backend = TransformersChatBackend()
    assert backend._model is None
    assert backend._tokenizer is None


def test_kaggle_mode_contracts_run_with_a_fake_backend(tmp_path: Path) -> None:
    class EchoBackend:
        model_name = "fake-chat-model"

        def generate(self, messages, *, max_new_tokens, max_input_tokens):
            if "Check whether" in messages[0]["content"]:
                return '{"verdict":"supported"}'
            chunk_id = re.search(r'chunk_id="([^"]+)"', messages[1]["content"]).group(1)
            return json.dumps({
                "claim": "Example evidence", "evidence": [{"chunk_id": chunk_id,
                                                             "quote": "Example evidence"}],
                "confidence": .7, "status": "supported",
            })

    source = tmp_path / "source.txt"
    source.write_text("Example evidence", encoding="utf-8")
    backend = EchoBackend()
    run = run_pipeline("What is here?", [source], config=PipelineConfig(mode="kaggle"),
                       embedder=LexicalHashEmbedder(),
                       generator=TransformersClaimGenerator(backend),
                       verifier=TransformersSupportVerifier(backend))
    assert run.final_answer.supporting_claim_ids
    assert run.trace.config_snapshot["language_model"] == "fake-chat-model"
