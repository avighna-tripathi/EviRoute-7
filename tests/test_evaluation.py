import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from eviroute.evaluation import EvaluationCase, EvaluationReport, load_cases, run_evaluation, score_run
from eviroute.pipeline import run_pipeline
from eviroute.schemas import FinalAnswer, RunRecord


def test_local_evaluation_saves_run_and_scores_grounded_evidence(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("Example evidence", encoding="utf-8")
    manifest = tmp_path / "cases.jsonl"
    manifest.write_text(json.dumps({
        "case_id": "example-1", "query": "What is stated?", "documents": ["source.txt"],
        "reference_answers": ["The source excerpt states: Example evidence"],
        "gold_evidence": [{"source_name": "source.txt", "quote": "Example evidence"}],
    }) + "\n", encoding="utf-8")
    cases = load_cases(manifest)
    with pytest.raises(ValueError, match="allow_local_smoke"):
        run_evaluation(cases, tmp_path, tmp_path / "blocked")
    report = run_evaluation(cases, tmp_path, tmp_path / "results", allow_local_smoke=True)
    assert report.diagnostic_only
    assert report.summary["exact_match"] == 1.0
    assert report.summary["route_evidence_recall"] == 1.0
    assert report.summary["final_evidence_precision"] == 1.0
    assert report.summary["failure_count"] == 0
    assert len(report.dataset_fingerprint) == 64
    run = RunRecord.model_validate_json((tmp_path / "results" / "example-1.run.json").read_text())
    saved_report = EvaluationReport.model_validate_json((tmp_path / "results" / "report.json").read_text())
    assert score_run(cases[0], run) == saved_report.scores[0]
    with pytest.raises(FileExistsError, match="already exists"):
        run_evaluation(cases, tmp_path, tmp_path / "results", allow_local_smoke=True)
    source.write_text("Example evidence changed", encoding="utf-8")
    changed = run_evaluation(cases, tmp_path, tmp_path / "changed", allow_local_smoke=True)
    assert changed.dataset_fingerprint != report.dataset_fingerprint


def test_unanswerable_case_requires_explicit_abstention(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("Example evidence", encoding="utf-8")
    case = EvaluationCase(case_id="none", query="What is missing?", documents=["source.txt"],
                          answerable=False)
    run = run_pipeline(case.query, [source])
    assert score_run(case, run).exact_match == 0
    abstained = FinalAnswer(answer="Insufficient verified evidence to answer.", confidence=0,
                            abstained=True, uncertainties=["No verified claim"],
                            trace_id=run.trace.trace_id)
    abstaining_run = run.model_copy(update={"final_answer": abstained})
    assert score_run(case, abstaining_run).exact_match == 1
    with pytest.raises(ValidationError, match="abstained answers"):
        FinalAnswer(answer="A", confidence=.5, abstained=True,
                    supporting_claim_ids=["a"], supporting_chunk_ids=["c"], trace_id="t")


def test_failures_count_as_zero_and_keep_the_trace(tmp_path: Path) -> None:
    case = EvaluationCase(case_id="missing", query="What happened?", documents=["absent.txt"],
                          reference_answers=["answer"])
    report = run_evaluation([case], tmp_path, tmp_path / "results", allow_local_smoke=True)
    assert report.summary["failure_count"] == 1
    assert report.summary["exact_match"] == 0
    assert report.scores[0].failed_stage == "ingestion"
    assert (tmp_path / "results" / "missing.failed-trace.json").exists()


def test_invalid_gold_quote_is_not_silently_scored(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("Example evidence", encoding="utf-8")
    case = EvaluationCase(case_id="bad-gold", query="What is stated?", documents=["source.txt"],
                          reference_answers=["answer"],
                          gold_evidence=[{"source_name": "source.txt", "quote": "Not in source"}])
    run = run_pipeline(case.query, [source])
    with pytest.raises(ValueError, match="does not fit any extracted chunk"):
        score_run(case, run)
