import json
from pathlib import Path

import pytest

from eviroute.comparison import ComparisonReport, run_comparison
from eviroute.evaluation import EvaluationCase, EvaluationReport
from eviroute.pipeline import PipelineConfig
from eviroute.routing import RouterConfig


def test_three_methods_use_the_same_cases_and_write_paired_deltas(tmp_path: Path) -> None:
    source = tmp_path / "study.txt"
    source.write_text(
        "Alpha evidence appears here. Beta filler sentence follows. Gamma details add length. "
        "Delta notes continue. Epsilon context ends.", encoding="utf-8",
    )
    case = EvaluationCase(case_id="alpha", query="What Alpha evidence appears?",
                          documents=["study.txt"], reference_answers=["Alpha evidence"],
                          gold_evidence=[{"source_name": "study.txt", "quote": "Alpha evidence"}])
    config = PipelineConfig(chunk_size_tokens=5, chunk_overlap_tokens=0,
                            routing=RouterConfig(fixed_top_k=2, minimum_threshold=.01))
    output = tmp_path / "comparison"
    comparison = run_comparison([case], tmp_path, output, config=config, allow_local_smoke=True)
    assert comparison.diagnostic_only
    assert set(comparison.method_reports) == {
        "adaptive_percentile", "fixed_top_k", "full_context_single_worker"
    }
    reports = {method: EvaluationReport.model_validate_json((output / path).read_text())
               for method, path in comparison.method_reports.items()}
    assert len({report.dataset_fingerprint for report in reports.values()}) == 1
    assert all(report.scores[0].failed_stage is None for report in reports.values())
    assert reports["fixed_top_k"].scores[0].selected_chunks == 2
    full_run = json.loads((output / "full_context_single_worker" / "alpha.run.json").read_text())
    assert reports["full_context_single_worker"].scores[0].selected_chunks == len(full_run["chunks"])
    assert comparison.proposed_minus_baseline["full_context_single_worker"]["selected_chunks"] < 0
    assert comparison.paired_case_counts["fixed_top_k"]["exact_match"] == 1
    assert ComparisonReport.model_validate_json((output / "comparison.json").read_text()) == comparison
    with pytest.raises(FileExistsError, match="already exists"):
        run_comparison([case], tmp_path, output, config=config, allow_local_smoke=True)
