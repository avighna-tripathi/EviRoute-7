"""Explicit ingestion-to-answer pipeline with stage traces and CPU-safe defaults."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from hashlib import blake2b
from pathlib import Path
import re
from typing import Callable, Mapping, Sequence, TypeVar
from uuid import uuid4

import numpy as np
import yaml

from eviroute.agents import ClaimGenerator, MockClaimGenerator, run_routed_workers
from eviroute.critic import CriticConfig, ExactQuoteVerifier, SupportVerifier, review_claims
from eviroute.executive import ExecutiveConfig, aggregate_answer
from eviroute.ingestion import IngestedDocument, ingest_document
from eviroute.memory import MemoryConfig, build_memory
from eviroute.routing import Embedder, RouterConfig, route_with_method
from eviroute.schemas import ExecutionTrace, RunRecord, TraceEvent


@dataclass(frozen=True)
class PipelineConfig:
    mode: str = "local"
    chunk_size_tokens: int = 512
    chunk_overlap_tokens: int = 64
    routing: RouterConfig = field(default_factory=RouterConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)
    aggregation: ExecutiveConfig = field(default_factory=ExecutiveConfig)

    def __post_init__(self) -> None:
        if self.mode not in {"local", "kaggle"}:
            raise ValueError("mode must be local or kaggle")
        if self.chunk_size_tokens < 1 or not 0 <= self.chunk_overlap_tokens < self.chunk_size_tokens:
            raise ValueError("chunk size must be positive and overlap smaller than size")
        if not self.critic.enabled:
            raise ValueError("a completed pipeline requires Critic review")

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> PipelineConfig:
        ingestion = values.get("ingestion", {})
        execution = values.get("execution", {})
        sections = (ingestion, execution, values.get("routing", {}),
                    values.get("memory", {}), values.get("critic", {}),
                    values.get("aggregation", {}))
        if any(not isinstance(section, Mapping) for section in sections):
            raise ValueError("pipeline configuration sections must be mappings")
        return cls(
            mode=execution.get("mode", "local"),
            chunk_size_tokens=ingestion.get("chunk_size_tokens", 512),
            chunk_overlap_tokens=ingestion.get("chunk_overlap_tokens", 64),
            routing=RouterConfig.from_mapping(values.get("routing", {})),
            memory=MemoryConfig.from_mapping(values.get("memory", {})),
            critic=CriticConfig.from_mapping(values.get("critic", {})),
            aggregation=ExecutiveConfig.from_mapping(values.get("aggregation", {})),
        )


def load_config(path: str | Path) -> PipelineConfig:
    try:
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError("pipeline configuration is not valid YAML") from exc
    if not isinstance(values, dict):
        raise ValueError("pipeline configuration must be a mapping")
    return PipelineConfig.from_mapping(values)


class LexicalHashEmbedder:
    """Deterministic local retrieval proxy; no downloaded model or GPU."""

    def __init__(self, dimensions: int = 1024) -> None:
        if dimensions < 1:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        result = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, value in enumerate(texts):
            for token in re.findall(r"\w+|[^\w\s]", value.casefold()):
                bucket = int.from_bytes(blake2b(token.encode("utf-8"), digest_size=8).digest(), "big")
                result[row, bucket % self.dimensions] += 1
        return result


class PipelineError(RuntimeError):
    def __init__(self, stage: str, trace: ExecutionTrace, reason: Exception) -> None:
        super().__init__(f"Pipeline failed during {stage}: {reason}")
        self.stage = stage
        self.trace = trace
        self.reason = reason


T = TypeVar("T")


def _snapshot(config: PipelineConfig, embedder: Embedder, generator: ClaimGenerator,
              verifier: SupportVerifier) -> dict[str, object]:
    memory = asdict(config.memory)
    memory["role_priors"] = {role.value: value for role, value in config.memory.role_priors.items()}
    return {
        "mode": config.mode,
        "ingestion": {"chunk_size_tokens": config.chunk_size_tokens,
                      "chunk_overlap_tokens": config.chunk_overlap_tokens},
        "routing": asdict(config.routing),
        "memory": memory,
        "critic": asdict(config.critic),
        "aggregation": asdict(config.aggregation),
        "embedder": type(embedder).__name__,
        "embedding_model": getattr(embedder, "model_name", None),
        "claim_generator": type(generator).__name__,
        "language_model": getattr(getattr(generator, "backend", None), "model_name", None),
        "support_verifier": type(verifier).__name__,
    }


def _stage(
    trace: ExecutionTrace, name: str, input_ids: Sequence[str],
    operation: Callable[[], T], output_ids: Callable[[T], Sequence[str]],
) -> T:
    started = datetime.now(timezone.utc)
    try:
        result = operation()
        outputs = list(output_ids(result))
    except Exception as exc:
        trace.events.append(TraceEvent(stage=name, status="failed", started_at=started,
                                       ended_at=datetime.now(timezone.utc),
                                       input_ids=list(input_ids), error=str(exc)))
        raise PipelineError(name, trace, exc) from exc
    trace.events.append(TraceEvent(stage=name, status="completed", started_at=started,
                                   ended_at=datetime.now(timezone.utc),
                                   input_ids=list(input_ids), output_ids=outputs))
    return result


def run_pipeline(
    query: str,
    paths: Sequence[str | Path],
    *,
    config: PipelineConfig = PipelineConfig(),
    embedder: Embedder | None = None,
    generator: ClaimGenerator | None = None,
    verifier: SupportVerifier | None = None,
) -> RunRecord:
    """Run the fixed state graph and return a fully validated, traceable run."""

    if not query.strip():
        raise ValueError("query must not be empty")
    if not paths:
        raise ValueError("at least one document path is required")
    if config.mode == "kaggle" and (embedder is None or generator is None):
        raise ValueError("kaggle mode requires explicit embedder and claim generator")
    embedder = embedder or LexicalHashEmbedder()
    generator = generator or MockClaimGenerator()
    verifier = verifier or ExactQuoteVerifier()
    trace = ExecutionTrace(trace_id=f"trace-{uuid4().hex}", query=query,
                           config_snapshot=_snapshot(config, embedder, generator, verifier))

    def ingest_all() -> list[IngestedDocument]:
        ingested = []
        for path in paths:
            item = ingest_document(path, chunk_size_tokens=config.chunk_size_tokens,
                                   chunk_overlap_tokens=config.chunk_overlap_tokens)
            if item.document.document_id in trace.document_ids:
                raise ValueError("duplicate document ID; supply distinct source files")
            trace.document_ids.append(item.document.document_id)
            ingested.append(item)
        return ingested

    ingested = _stage(trace, "ingestion", [Path(path).name for path in paths],
                      ingest_all, lambda items: [item.document.document_id for item in items])
    documents = [item.document for item in ingested]
    chunks = [chunk for item in ingested for chunk in item.chunks]
    routing = _stage(trace, "routing", [chunk.chunk_id for chunk in chunks],
                     lambda: route_with_method(query, chunks, embedder, config.routing),
                     lambda result: result.selected_chunk_ids)
    claims = _stage(trace, "specialists", list(routing.selected_chunk_ids),
                    lambda: run_routed_workers(query, chunks, routing, generator),
                    lambda items: [item.claim_id for item in items])
    memory = _stage(trace, "memory", [claim.claim_id for claim in claims],
                    lambda: build_memory(claims, config.memory),
                    lambda result: [record.memory_id for record in result.records])
    critic = _stage(trace, "critic", [claim.claim_id for claim in claims],
                    lambda: review_claims(claims, chunks, memory.records, verifier, config.critic),
                    lambda results: [result.claim_id for result in results])
    executive = _stage(trace, "executive", [result.claim_id for result in critic],
                       lambda: aggregate_answer(claims, memory.records, critic, chunks,
                                                trace.trace_id, config.aggregation),
                       lambda result: [result.final_answer.trace_id])
    run = _stage(trace, "validation", [executive.final_answer.trace_id],
                 lambda: RunRecord(documents=documents, chunks=chunks,
                                   routes=list(routing.decisions), claims=claims,
                                   memories=list(memory.records), critic_results=critic,
                                   final_answer=executive.final_answer, trace=trace),
                 lambda result: [result.final_answer.trace_id])
    return RunRecord.model_validate(run.model_dump())
