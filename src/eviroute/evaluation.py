"""Benchmark case loading, evidence scoring, and reproducible run reports."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import re
from typing import Sequence

from pydantic import Field, model_validator

from eviroute.agents import ClaimGenerator, MockClaimGenerator
from eviroute.critic import SupportVerifier
from eviroute.pipeline import (
    Embedder, LexicalHashEmbedder, PipelineConfig, PipelineError,
    load_config, run_pipeline,
)
from eviroute.schemas import EvidenceChunk, ExecutionTrace, Record, RunRecord


class GoldEvidence(Record):
    source_name: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    page_number: int | None = Field(default=None, ge=1)


class EvaluationCase(Record):
    case_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$", min_length=1)
    query: str = Field(min_length=1)
    documents: list[str] = Field(min_length=1)
    answerable: bool = True
    reference_answers: list[str] = Field(default_factory=list)
    gold_evidence: list[GoldEvidence] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_labels(self) -> EvaluationCase:
        if self.answerable and not self.reference_answers:
            raise ValueError("answerable cases require reference answers")
        if not self.answerable and self.reference_answers:
            raise ValueError("unanswerable cases cannot have reference answers")
        if any(not item.strip() for item in self.documents + self.reference_answers):
            raise ValueError("document paths and reference answers cannot be blank")
        if len({Path(item).name for item in self.documents}) != len(self.documents):
            raise ValueError("document filenames must be unique within a case")
        if any(label.source_name not in {Path(item).name for item in self.documents}
               for label in self.gold_evidence):
            raise ValueError("gold evidence must name a document in the case")
        return self


class CaseScore(Record):
    case_id: str
    trace_id: str | None = None
    failed_stage: str | None = None
    exact_match: float = Field(ge=0, le=1)
    token_f1: float = Field(ge=0, le=1)
    abstained: bool = False
    route_evidence_precision: float | None = Field(default=None, ge=0, le=1)
    route_evidence_recall: float | None = Field(default=None, ge=0, le=1)
    final_evidence_precision: float | None = Field(default=None, ge=0, le=1)
    final_evidence_recall: float | None = Field(default=None, ge=0, le=1)
    selected_chunks: int = Field(ge=0)
    worker_activations: int = Field(ge=0)
    latency_seconds: float = Field(ge=0)


class EvaluationReport(Record):
    dataset: str
    dataset_fingerprint: str
    generated_at: datetime
    diagnostic_only: bool
    config_snapshot: dict[str, object]
    scores: list[CaseScore]
    summary: dict[str, float | int | None]


def load_cases(path: str | Path) -> list[EvaluationCase]:
    cases: list[EvaluationCase] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                cases.append(EvaluationCase.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"invalid evaluation case on line {line_number}: {exc}") from exc
    if not cases:
        raise ValueError("evaluation dataset contains no cases")
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("evaluation case IDs must be unique")
    return cases


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def _answer_text(text: str) -> str:
    return re.sub(r"\[[^\]]+\]", "", text)


def _token_f1(prediction: str, reference: str) -> float:
    predicted = Counter(_tokens(prediction))
    expected = Counter(_tokens(reference))
    overlap = sum((predicted & expected).values())
    if not predicted or not expected or not overlap:
        return 0.0
    precision = overlap / sum(predicted.values())
    recall = overlap / sum(expected.values())
    return 2 * precision * recall / (precision + recall)


def _latency(trace: ExecutionTrace) -> float:
    return sum((event.ended_at - event.started_at).total_seconds() for event in trace.events)


def _evidence_scores(
    case: EvaluationCase, run: RunRecord, selected_ids: set[str],
) -> tuple[float | None, float | None]:
    if not case.gold_evidence:
        return None, None
    source_by_id = {document.document_id: document.source_name for document in run.documents}

    def matches(label: GoldEvidence, chunk: EvidenceChunk) -> bool:
        return (source_by_id[chunk.document_id] == label.source_name
                and (label.page_number is None or label.page_number == chunk.page_number)
                and label.quote in chunk.text)

    gold_matches = [{chunk.chunk_id for chunk in run.chunks if matches(label, chunk)}
                    for label in case.gold_evidence]
    if any(not ids for ids in gold_matches):
        raise ValueError(f"gold evidence in case {case.case_id} does not fit any extracted chunk")
    recall = sum(bool(ids & selected_ids) for ids in gold_matches) / len(gold_matches)
    gold_chunk_ids = set().union(*gold_matches)
    precision = (len(selected_ids & gold_chunk_ids) / len(selected_ids)) if selected_ids else 0.0
    return precision, recall


def score_run(case: EvaluationCase, run: RunRecord) -> CaseScore:
    if case.query != run.trace.query:
        raise ValueError(f"query mismatch for case {case.case_id}")
    if {Path(item).name for item in case.documents} != {document.source_name for document in run.documents}:
        raise ValueError(f"document mismatch for case {case.case_id}")
    if case.answerable:
        prediction = _answer_text(run.final_answer.answer) if not run.final_answer.abstained else ""
        exact = float(any(_tokens(prediction) == _tokens(reference)
                          for reference in case.reference_answers))
        token_f1 = max(_token_f1(prediction, reference) for reference in case.reference_answers)
    else:
        exact = token_f1 = float(run.final_answer.abstained)
    routed_ids = {decision.chunk_id for decision in run.routes if decision.selected}
    final_ids = set(run.final_answer.supporting_chunk_ids)
    route_precision, route_recall = _evidence_scores(case, run, routed_ids)
    final_precision, final_recall = _evidence_scores(case, run, final_ids)
    return CaseScore(
        case_id=case.case_id, trace_id=run.trace.trace_id, exact_match=exact, token_f1=token_f1,
        abstained=run.final_answer.abstained, route_evidence_precision=route_precision,
        route_evidence_recall=route_recall, final_evidence_precision=final_precision,
        final_evidence_recall=final_recall, selected_chunks=len(routed_ids),
        worker_activations=len({claim.agent_role for claim in run.claims}),
        latency_seconds=_latency(run.trace),
    )


def _failed_score(case: EvaluationCase, error: PipelineError) -> CaseScore:
    return CaseScore(case_id=case.case_id, trace_id=error.trace.trace_id,
                     failed_stage=error.stage, exact_match=0, token_f1=0,
                     selected_chunks=0, worker_activations=0,
                     latency_seconds=_latency(error.trace))


def _summary(scores: Sequence[CaseScore]) -> dict[str, float | int | None]:
    def mean(values: Sequence[float]) -> float | None:
        return sum(values) / len(values) if values else None

    return {
        "case_count": len(scores),
        "failure_count": sum(score.failed_stage is not None for score in scores),
        "failure_rate": mean([float(score.failed_stage is not None) for score in scores]),
        "exact_match": mean([score.exact_match for score in scores]),
        "token_f1": mean([score.token_f1 for score in scores]),
        "route_evidence_precision": mean([score.route_evidence_precision for score in scores
                                          if score.route_evidence_precision is not None]),
        "route_evidence_recall": mean([score.route_evidence_recall for score in scores
                                       if score.route_evidence_recall is not None]),
        "final_evidence_precision": mean([score.final_evidence_precision for score in scores
                                          if score.final_evidence_precision is not None]),
        "final_evidence_recall": mean([score.final_evidence_recall for score in scores
                                       if score.final_evidence_recall is not None]),
        "abstention_rate": mean([float(score.abstained) for score in scores]),
        "mean_worker_activations": mean([float(score.worker_activations) for score in scores]),
        "mean_latency_seconds": mean([score.latency_seconds for score in scores]),
    }


def _dataset_fingerprint(cases: Sequence[EvaluationCase], root: Path) -> str:
    digest = sha256()
    for case in cases:
        digest.update(case.model_dump_json().encode("utf-8"))
        for relative_path in case.documents:
            source = root / relative_path
            digest.update(relative_path.encode("utf-8"))
            digest.update(sha256(source.read_bytes()).digest() if source.is_file() else b"MISSING")
    return digest.hexdigest()


def run_evaluation(
    cases: Sequence[EvaluationCase], dataset_root: str | Path, output_dir: str | Path,
    *, config: PipelineConfig = PipelineConfig(), embedder: Embedder | None = None,
    generator: ClaimGenerator | None = None, verifier: SupportVerifier | None = None,
    allow_local_smoke: bool = False,
) -> EvaluationReport:
    """Run each case, retain complete traces, and write an aggregate report."""

    if not cases or len({case.case_id for case in cases}) != len(cases):
        raise ValueError("evaluation requires unique, nonempty case IDs")
    if config.mode == "kaggle" and (embedder is None or generator is None):
        raise ValueError("kaggle evaluation requires explicit embedder and claim generator")
    diagnostic = (config.mode == "local" or embedder is None or generator is None
                  or isinstance(embedder, LexicalHashEmbedder)
                  or isinstance(generator, MockClaimGenerator))
    if diagnostic and not allow_local_smoke:
        raise ValueError("local or mock evaluation requires allow_local_smoke=True")
    root = Path(dataset_root)
    destination = Path(output_dir)
    if (destination / "report.json").exists():
        raise FileExistsError("evaluation report already exists; choose a new output directory")
    destination.mkdir(parents=True, exist_ok=True)
    scores: list[CaseScore] = []
    snapshot: dict[str, object] = {}
    for case in cases:
        paths = [root / path for path in case.documents]
        try:
            run = run_pipeline(case.query, paths, config=config, embedder=embedder,
                               generator=generator, verifier=verifier)
        except PipelineError as error:
            snapshot = error.trace.config_snapshot
            (destination / f"{case.case_id}.failed-trace.json").write_text(
                error.trace.model_dump_json(indent=2), encoding="utf-8"
            )
            scores.append(_failed_score(case, error))
            continue
        snapshot = run.trace.config_snapshot
        score = score_run(case, run)
        (destination / f"{case.case_id}.run.json").write_text(
            run.model_dump_json(indent=2), encoding="utf-8"
        )
        scores.append(score)
    report = EvaluationReport(
        dataset=str(root),
        dataset_fingerprint=_dataset_fingerprint(cases, root),
        generated_at=datetime.now(timezone.utc), diagnostic_only=diagnostic,
        config_snapshot=snapshot, scores=scores, summary=_summary(scores),
    )
    (destination / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate EviRoute-7 on a JSONL case manifest")
    parser.add_argument("--dataset", required=True, help="JSONL case manifest")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", help="Optional pipeline YAML configuration")
    parser.add_argument("--allow-local-smoke", action="store_true")
    arguments = parser.parse_args(argv)
    dataset = Path(arguments.dataset)
    cases = load_cases(dataset)
    config = load_config(arguments.config) if arguments.config else PipelineConfig()
    report = run_evaluation(cases, dataset.parent, arguments.output_dir, config=config,
                            allow_local_smoke=arguments.allow_local_smoke)
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
