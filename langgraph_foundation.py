"""LangGraph foundation and standard worker agents for EviRoute."""

from __future__ import annotations
import json
import os
import re
from typing import Annotated, Any, Callable

import numpy as np
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from typing_extensions import TypedDict


DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL_NAME = "llama3.1"
DEFAULT_API_KEY = "ollama"
CLAIM_SPLIT_PATTERN = re.compile(r"\s+(?:is|are|was|were|means|equals|=|:)\s+", re.IGNORECASE)

HISTORICAL_RELIABILITIES: dict[str, dict[str, float]] = {
    "Math": {"numeric": 0.90, "logical": 0.72, "code": 0.60, "broad": 0.55, "general": 0.70},
    "Logic": {"numeric": 0.74, "logical": 0.92, "code": 0.68, "broad": 0.64, "general": 0.78},
    "Fact": {"numeric": 0.80, "logical": 0.76, "code": 0.58, "broad": 0.72, "general": 0.88},
    "Code": {"numeric": 0.66, "logical": 0.75, "code": 0.93, "broad": 0.55, "general": 0.71},
    "Summary": {"numeric": 0.58, "logical": 0.62, "code": 0.50, "broad": 0.80, "general": 0.69},
}


def merge_agent_responses(
    left: dict[str, list[dict[str, Any]]],
    right: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Merge worker updates arriving from parallel branches."""
    merged = dict(left)
    for agent_name, responses in right.items():
        merged[agent_name] = responses
    return merged


class GraphState(TypedDict):
    """State shared across the EviRoute LangGraph workflow."""

    original_query: str
    routed_chunks: dict[str, list[dict[str, Any]]]
    agent_responses: Annotated[
        dict[str, list[dict[str, Any]]],
        merge_agent_responses,
    ]
    conflict_flags: bool
    final_answer: str


class WorkerResponse(TypedDict):
    """Strict JSON output schema expected from each worker agent."""

    claim: str
    confidence_score: float


class ExecutivePrior(TypedDict):
    """Prior candidates proposed for executive aggregation."""

    answer: str
    prior_probability: float


def _is_kaggle_environment() -> bool:
    """Detect whether the code is running inside Kaggle."""
    return bool(
        os.getenv("KAGGLE_KERNEL_RUN_TYPE")
        or os.getenv("KAGGLE_URL_BASE")
        or os.getenv("KAGGLE_DATA_PROXY_TOKEN")
    )


def _extract_text_from_prompt_input(prompt_input: Any) -> str:
    """Flatten a LangChain prompt value into plain text for mock inference."""
    if hasattr(prompt_input, "to_messages"):
        messages = prompt_input.to_messages()
    elif isinstance(prompt_input, list):
        messages = prompt_input
    else:
        messages = [prompt_input]

    contents: list[str] = []
    for message in messages:
        if isinstance(message, BaseMessage):
            contents.append(str(message.content))
        else:
            contents.append(str(message))
    return "\n".join(contents)


def _mock_worker_response(prompt_text: str) -> str:
    """Generate a deterministic worker-style JSON response for offline testing."""
    chunk_match = re.search(r"Assigned chunk texts:\n(.*)\n\nRespond with JSON only\.", prompt_text, re.DOTALL)
    chunk_text = chunk_match.group(1).strip() if chunk_match else ""
    first_sentence = re.split(r"(?<=[.!?])\s+", chunk_text, maxsplit=1)[0].strip()
    claim = first_sentence or "No clear evidence extracted from assigned chunks."

    normalized = claim.lower()
    confidence = 0.72
    if any(token in normalized for token in ("contradict", "conflict", "dynamic", "posterior")):
        confidence = 0.84
    elif any(token in normalized for token in ("summary", "overview", "broad")):
        confidence = 0.68
    elif any(char.isdigit() for char in normalized):
        confidence = 0.80

    return json.dumps(
        {
            "claim": claim,
            "confidence_score": confidence,
        }
    )


def _mock_prior_response(prompt_text: str) -> str:
    """Generate a deterministic prior distribution for executive aggregation."""
    query_match = re.search(r"User query:\n(.*)", prompt_text, re.DOTALL)
    query = query_match.group(1).strip() if query_match else "the query"

    candidates = [
        {
            "answer": f"The most likely answer is that {query.lower()} is handled through reliability-weighted evidence aggregation.",
            "prior_probability": 0.50,
        },
        {
            "answer": f"A plausible answer is that {query.lower()} is handled through majority voting across agents.",
            "prior_probability": 0.20,
        },
        {
            "answer": f"Another possibility is that {query.lower()} cannot be resolved with the available evidence.",
            "prior_probability": 0.30,
        },
    ]
    return json.dumps({"candidates": candidates})


def _mock_executive_response(prompt_text: str) -> str:
    """Generate a concise executive synthesis for mock mode."""
    best_answer_match = re.search(
        r"Top posterior candidate:\n(.*?)\n\nPosterior probability:\n(.*?)\n\nResolved facts from Memory:\n(.*?)\n\nAll posterior candidates:",
        prompt_text,
        re.DOTALL,
    )
    if not best_answer_match:
        return "Insufficient evidence to synthesize a final answer."

    best_answer = best_answer_match.group(1).strip()
    posterior = best_answer_match.group(2).strip()
    resolved_facts = best_answer_match.group(3).strip()
    fact_count = resolved_facts.count("'claim'") + resolved_facts.count('"claim"')

    return (
        f"{best_answer} "
        f"This conclusion is supported by {fact_count} resolved fact(s) from the Memory Agent "
        f"with an estimated posterior probability of {posterior}."
    )


def _build_mock_llm_runnable() -> RunnableLambda:
    """Create a lightweight runnable that mimics the LLM for Kaggle or offline testing."""
    def _invoke(prompt_input: Any) -> AIMessage:
        prompt_text = _extract_text_from_prompt_input(prompt_input)

        if "Generate a small prior distribution over possible answers" in prompt_text:
            return AIMessage(content=_mock_prior_response(prompt_text))
        if "Return exactly one JSON object with this shape" in prompt_text:
            return AIMessage(content=_mock_worker_response(prompt_text))
        if "You are the Executive Agent for EviRoute." in prompt_text:
            return AIMessage(content=_mock_executive_response(prompt_text))

        return AIMessage(content="{}")

    return RunnableLambda(_invoke)


def build_mock_llm(
    model_name: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.0,
) -> Any:
    """Create a real or fallback LLM client depending on the runtime environment."""
    llm_mode = (os.getenv("EVIROUTE_LLM_MODE") or "").strip().lower()
    if llm_mode == "mock":
        return _build_mock_llm_runnable()
    if not llm_mode and _is_kaggle_environment():
        return _build_mock_llm_runnable()

    resolved_model_name = model_name or os.getenv("OPENAI_MODEL") or os.getenv("OLLAMA_MODEL") or DEFAULT_MODEL_NAME
    resolved_base_url = base_url or os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL") or DEFAULT_BASE_URL
    resolved_api_key = api_key or os.getenv("OPENAI_API_KEY") or DEFAULT_API_KEY

    return ChatOpenAI(
        model=resolved_model_name,
        base_url=resolved_base_url,
        api_key=resolved_api_key,
        temperature=temperature,
    )


def _safe_json_object(payload: Any) -> dict[str, Any]:
    """Best-effort conversion of model output into a JSON object."""
    if isinstance(payload, dict):
        return payload

    if isinstance(payload, str):
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}

    return {}


def _normalize_worker_response(payload: Any, fallback_claim: str) -> WorkerResponse:
    """Validate and coerce worker output into the required strict schema."""
    parsed = _safe_json_object(payload)
    claim = str(parsed.get("claim", fallback_claim)).strip() or fallback_claim

    try:
        confidence_score = float(parsed.get("confidence_score", 0.0))
    except (TypeError, ValueError):
        confidence_score = 0.0

    confidence_score = max(0.0, min(1.0, confidence_score))
    return {
        "claim": claim,
        "confidence_score": confidence_score,
    }


def _categorize_claim(claim: str) -> str:
    """Infer a coarse claim type for reliability weighting."""
    normalized = claim.lower()
    if re.search(r"\d", normalized):
        return "numeric"
    if any(token in normalized for token in ("if ", "then ", "therefore", "implies", "contradict")):
        return "logical"
    if any(token in normalized for token in ("function", "class", "api", "code", "algorithm", "bug")):
        return "code"
    if any(token in normalized for token in ("summary", "overall", "generally", "in broad terms")):
        return "broad"
    return "general"


def _extract_entity_value(claim: str) -> tuple[str, str]:
    """Split a claim into a comparison key and proposed value."""
    normalized = " ".join(claim.strip().split())
    if not normalized:
        return "", ""

    parts = CLAIM_SPLIT_PATTERN.split(normalized, maxsplit=1)
    if len(parts) == 2:
        entity, value = parts
        return entity.lower(), value.strip().lower()

    tokens = normalized.lower().split()
    entity = " ".join(tokens[: min(5, len(tokens))])
    return entity, normalized.lower()


def _dawid_skene_vote(responses: list[dict[str, Any]]) -> dict[str, Any]:
    """Resolve conflicting observations with confidence and reliability weighting."""
    if not responses:
        return {
            "claim": "",
            "confidence_score": 0.0,
            "supporting_agents": [],
            "resolution_method": "simplified_dawid_skene",
        }

    weights_by_value: dict[str, float] = {}
    confidence_by_value: dict[str, list[float]] = {}
    reliability_by_value: dict[str, list[float]] = {}
    example_claim_by_value: dict[str, str] = {}
    support_by_value: dict[str, list[str]] = {}

    for response in responses:
        claim = str(response.get("claim", "")).strip()
        confidence_score = float(response.get("confidence_score", 0.0))
        source_agent = str(response.get("source_agent", "Unknown"))
        claim_type = _categorize_claim(claim)
        reliability = HISTORICAL_RELIABILITIES.get(source_agent, {}).get(claim_type, 0.60)

        _, value = _extract_entity_value(claim)
        value_key = value or claim.lower()
        weight = max(0.0, min(1.0, confidence_score)) * reliability

        weights_by_value[value_key] = weights_by_value.get(value_key, 0.0) + weight
        confidence_by_value.setdefault(value_key, []).append(
            max(0.0, min(1.0, confidence_score))
        )
        reliability_by_value.setdefault(value_key, []).append(reliability)
        example_claim_by_value.setdefault(value_key, claim)
        support_by_value.setdefault(value_key, []).append(source_agent)

    winning_value, winning_weight = max(weights_by_value.items(), key=lambda item: item[1])
    total_weight = sum(weights_by_value.values())
    normalized_support = winning_weight / total_weight if total_weight > 0 else 0.0
    mean_confidence = float(np.mean(confidence_by_value[winning_value]))
    mean_reliability = float(np.mean(reliability_by_value[winning_value]))
    resolved_confidence = normalized_support * mean_confidence * mean_reliability

    return {
        "claim": example_claim_by_value[winning_value],
        "confidence_score": float(resolved_confidence),
        "supporting_agents": support_by_value[winning_value],
        "resolution_method": "simplified_dawid_skene",
    }


def _generate_prior_candidates(
    original_query: str,
    llm: Any = None,
) -> list[ExecutivePrior]:
    """Generate a lightweight prior distribution over candidate answers."""
    prior_llm = llm or build_mock_llm()
    parser = JsonOutputParser()
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "Generate a small prior distribution over possible answers to the user query. "
                    "Return JSON only as an object with a 'candidates' key whose value is a list "
                    "of exactly 3 objects. Each object must have: "
                    '{{"answer": "candidate answer", "prior_probability": 0.33}}. '
                    "The prior probabilities must sum to 1.0."
                ),
            ),
            ("human", "User query:\n{original_query}"),
        ]
    )
    chain = prompt | prior_llm | parser
    try:
        parsed = chain.invoke({"original_query": original_query})
    except Exception:
        parsed = {"candidates": []}

    raw_candidates = parsed.get("candidates", [])
    if not raw_candidates:
        return [
            {"answer": "Insufficient evidence to answer the query.", "prior_probability": 1.0},
            {"answer": "The query may have multiple plausible interpretations.", "prior_probability": 0.0},
            {"answer": "Additional evidence is required.", "prior_probability": 0.0},
        ]

    candidates: list[ExecutivePrior] = []
    for candidate in raw_candidates[:3]:
        candidates.append(
            {
                "answer": str(candidate.get("answer", "")).strip(),
                "prior_probability": float(candidate.get("prior_probability", 0.0)),
            }
        )

    total_prior = sum(max(0.0, item["prior_probability"]) for item in candidates)
    if total_prior <= 0:
        uniform = 1.0 / max(1, len(candidates))
        return [
            {"answer": item["answer"], "prior_probability": uniform}
            for item in candidates
        ]

    return [
        {
            "answer": item["answer"],
            "prior_probability": max(0.0, item["prior_probability"]) / total_prior,
        }
        for item in candidates
    ]


def _token_overlap_score(candidate: str, claim: str) -> float:
    """Estimate semantic support with simple normalized token overlap."""
    candidate_tokens = set(re.findall(r"\w+", candidate.lower()))
    claim_tokens = set(re.findall(r"\w+", claim.lower()))
    if not candidate_tokens or not claim_tokens:
        return 0.0

    overlap = candidate_tokens & claim_tokens
    union = candidate_tokens | claim_tokens
    return len(overlap) / len(union)


def _compute_log_likelihood(
    candidate_answer: str,
    resolved_facts: list[dict[str, Any]],
) -> float:
    """Compute a reliability-calibrated likelihood for one candidate answer."""
    log_likelihood = 0.0

    for fact in resolved_facts:
        claim = str(fact.get("claim", "")).strip()
        if not claim:
            continue

        support_agents = fact.get("supporting_agents", [])
        if support_agents:
            supporting_sigma = [
                HISTORICAL_RELIABILITIES.get(agent_name, {}).get(
                    _categorize_claim(claim), 0.60
                )
                for agent_name in support_agents
            ]
            sigma = float(np.mean(supporting_sigma))
        else:
            sigma = 0.60

        confidence = max(0.0, min(1.0, float(fact.get("confidence_score", 0.0))))
        support = _token_overlap_score(candidate_answer, claim)
        p_response_given_answer = sigma * confidence * support
        p_response_given_answer += (1.0 - sigma) * (1.0 - support) * 0.1

        log_likelihood += float(np.log(max(p_response_given_answer, 1e-6)))

    return float(log_likelihood)


def executive_node(
    state: GraphState,
    llm: Any = None,
) -> dict[str, Any]:
    """Aggregate Memory outputs into a final answer with a BNE-style posterior."""
    executive_llm = llm or build_mock_llm()
    resolved_facts = list(state.get("agent_responses", {}).get("Memory", []))
    prior_candidates = _generate_prior_candidates(state["original_query"], llm=executive_llm)

    posterior_candidates: list[dict[str, Any]] = []
    log_evidence_terms: list[float] = []

    for candidate in prior_candidates:
        prior_probability = max(1e-6, float(candidate["prior_probability"]))
        log_prior = float(np.log(prior_probability))
        log_likelihood = _compute_log_likelihood(candidate["answer"], resolved_facts)
        log_posterior_unnormalized = log_prior + log_likelihood
        log_evidence_terms.append(log_posterior_unnormalized)
        posterior_candidates.append(
            {
                "answer": candidate["answer"],
                "prior_probability": prior_probability,
                "log_likelihood": log_likelihood,
                "log_posterior_unnormalized": log_posterior_unnormalized,
            }
        )

    if posterior_candidates:
        max_log_posterior = max(log_evidence_terms)
        normalizer = sum(
            float(np.exp(candidate["log_posterior_unnormalized"] - max_log_posterior))
            for candidate in posterior_candidates
        )
    else:
        max_log_posterior = 0.0
        normalizer = 1.0

    for candidate in posterior_candidates:
        candidate["posterior_probability"] = float(
            np.exp(candidate["log_posterior_unnormalized"] - max_log_posterior) / normalizer
        )

    posterior_candidates.sort(
        key=lambda candidate: candidate["posterior_probability"],
        reverse=True,
    )
    best_candidate = posterior_candidates[0] if posterior_candidates else {
        "answer": "Insufficient evidence to answer the query.",
        "posterior_probability": 1.0,
    }

    synthesis_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are the Executive Agent for EviRoute. "
                    "Synthesize a coherent final answer using the provided posterior ranking "
                    "and resolved facts. Stay faithful to the top posterior candidate while "
                    "briefly reflecting uncertainty where appropriate."
                ),
            ),
            (
                "human",
                (
                    "Original query:\n{original_query}\n\n"
                    "Top posterior candidate:\n{best_answer}\n\n"
                    "Posterior probability:\n{best_posterior}\n\n"
                    "Resolved facts from Memory:\n{resolved_facts}\n\n"
                    "All posterior candidates:\n{posterior_candidates}\n\n"
                    "Write a concise final answer."
                ),
            ),
        ]
    )
    synthesis_chain = synthesis_prompt | executive_llm | StrOutputParser()
    try:
        final_answer = synthesis_chain.invoke(
            {
                "original_query": state["original_query"],
                "best_answer": best_candidate["answer"],
                "best_posterior": f'{best_candidate["posterior_probability"]:.4f}',
                "resolved_facts": resolved_facts,
                "posterior_candidates": posterior_candidates,
            }
        )
    except Exception:
        final_answer = (
            f"{best_candidate['answer']} "
            f"(posterior={best_candidate['posterior_probability']:.4f})"
        )

    return {"final_answer": final_answer}


def memory_node(state: GraphState) -> dict[str, Any]:
    """Resolve cross-agent contradictions using weighted truth discovery."""
    existing_responses = dict(state.get("agent_responses", {}))
    candidate_groups: dict[str, list[dict[str, Any]]] = {}

    for agent_name in ("Math", "Logic", "Fact", "Code", "Summary"):
        for response in existing_responses.get(agent_name, []):
            claim = str(response.get("claim", "")).strip()
            if not claim:
                continue

            entity_key, _ = _extract_entity_value(claim)
            normalized_key = entity_key or claim.lower()
            enriched_response = {
                "claim": claim,
                "confidence_score": float(response.get("confidence_score", 0.0)),
                "source_agent": agent_name,
            }
            candidate_groups.setdefault(normalized_key, []).append(enriched_response)

    consolidated_facts: list[dict[str, Any]] = []
    conflict_detected = False

    for grouped_responses in candidate_groups.values():
        unique_values = {
            _extract_entity_value(response["claim"])[1] or response["claim"].lower()
            for response in grouped_responses
        }
        if len(unique_values) > 1:
            conflict_detected = True

        consolidated_facts.append(_dawid_skene_vote(grouped_responses))

    existing_responses["Memory"] = consolidated_facts
    return {
        "agent_responses": existing_responses,
        "conflict_flags": conflict_detected,
    }


def create_worker_node(
    agent_name: str,
    system_prompt: str,
    llm: Any = None,
) -> Callable[[GraphState], dict[str, Any]]:
    """Create a LangGraph-compatible worker node for a specialized agent."""
    parser = JsonOutputParser()
    worker_llm = llm or build_mock_llm()
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    f"{system_prompt}\n"
                    "You are the {agent_name} worker in EviRoute. "
                    "Read the provided evidence carefully and answer using only the "
                    "required JSON schema.\n"
                    'Return exactly one JSON object with this shape: '
                    '{{"claim": "extracted fact", "confidence_score": 0.0}}\n'
                    "The confidence_score must be a float between 0.0 and 1.0."
                ),
            ),
            (
                "human",
                (
                    "User query:\n{original_query}\n\n"
                    "Assigned chunk texts:\n{chunk_text}\n\n"
                    "Respond with JSON only."
                ),
            ),
        ]
    ).partial(agent_name=agent_name)

    def worker_node(state: GraphState) -> dict[str, Any]:
        assigned_chunks = state["routed_chunks"].get(agent_name, [])
        if not assigned_chunks:
            empty_response: WorkerResponse = {
                "claim": f"No routed evidence for {agent_name}.",
                "confidence_score": 0.0,
            }
            updated_responses = dict(state.get("agent_responses", {}))
            updated_responses.setdefault(agent_name, []).append(empty_response)
            return {"agent_responses": updated_responses}

        chunk_text = "\n\n".join(chunk["text"] for chunk in assigned_chunks)
        chain = prompt | worker_llm | parser
        fallback_claim = f"{agent_name} could not produce a valid structured claim."
        try:
            parsed_response = chain.invoke(
                {
                    "original_query": state["original_query"],
                    "chunk_text": chunk_text,
                }
            )
        except Exception:
            parsed_response = {}

        normalized_response = _normalize_worker_response(
            parsed_response,
            fallback_claim=fallback_claim,
        )

        updated_responses = dict(state.get("agent_responses", {}))
        updated_responses.setdefault(agent_name, []).append(normalized_response)
        return {"agent_responses": updated_responses}

    return worker_node


MATH_NODE = create_worker_node(
    "Math",
    (
        "Focus on numerical reasoning, formulas, quantitative relationships, "
        "and computation-heavy evidence."
    ),
)

LOGIC_NODE = create_worker_node(
    "Logic",
    (
        "Focus on entailment, contradiction checks, deductive structure, "
        "and internal consistency."
    ),
)

FACT_NODE = create_worker_node(
    "Fact",
    (
        "Focus on grounded factual extraction and whether the evidence directly "
        "supports the query."
    ),
)

CODE_NODE = create_worker_node(
    "Code",
    (
        "Focus on algorithms, implementation details, code behavior, and "
        "software-system implications."
    ),
)

SUMMARY_NODE = create_worker_node(
    "Summary",
    (
        "Focus on compressing the strongest evidence into a concise, faithful "
        "statement without introducing unsupported details."
    ),
)
