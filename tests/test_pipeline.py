from pathlib import Path

import numpy as np
import pytest

from eviroute.__main__ import main
from eviroute.pipeline import PipelineConfig, PipelineError, load_config, run_pipeline
from eviroute.schemas import RunRecord


def test_local_pipeline_records_selective_execution_and_provenance(tmp_path: Path) -> None:
    source = tmp_path / "notes.txt"
    source.write_text("The experiment reports a measured result. An unrelated paragraph follows.",
                      encoding="utf-8")
    run = run_pipeline("What result does the experiment report?", [source],
                       config=PipelineConfig(chunk_size_tokens=7, chunk_overlap_tokens=0))
    assert [event.stage for event in run.trace.events] == [
        "ingestion", "routing", "specialists", "memory", "critic", "executive", "validation"
    ]
    assert all(event.status == "completed" and event.ended_at >= event.started_at
               for event in run.trace.events)
    selected_roles = {role.value for route in run.routes for role in route.roles}
    assert {claim.agent_role.value for claim in run.claims} == selected_roles
    assert run.final_answer.supporting_chunk_ids
    assert run.trace.config_snapshot["embedder"] == "LexicalHashEmbedder"
    assert run.trace.config_snapshot["claim_generator"] == "MockClaimGenerator"
    assert RunRecord.model_validate_json(run.model_dump_json()) == run


def test_failure_keeps_a_trace_with_the_failed_stage(tmp_path: Path) -> None:
    source = tmp_path / "empty.txt"
    source.write_text("  ", encoding="utf-8")
    with pytest.raises(PipelineError) as caught:
        run_pipeline("What does it say?", [source])
    assert caught.value.stage == "ingestion"
    assert caught.value.trace.document_ids == []
    assert caught.value.trace.events[-1].status == "failed"
    assert "extractable text" in caught.value.trace.events[-1].error


def test_downstream_failure_keeps_completed_ingestion_trace(tmp_path: Path) -> None:
    class InvalidEmbedder:
        def embed(self, texts):
            return np.zeros((len(texts), 3), dtype=np.float32)

    source = tmp_path / "notes.txt"
    source.write_text("Example evidence", encoding="utf-8")
    with pytest.raises(PipelineError) as caught:
        run_pipeline("What is here?", [source], embedder=InvalidEmbedder())
    trace = caught.value.trace
    assert caught.value.stage == "routing"
    assert len(trace.document_ids) == 1
    assert [event.status for event in trace.events] == ["completed", "failed"]


def test_cli_saves_the_complete_run_and_loads_base_config(tmp_path: Path) -> None:
    source = tmp_path / "notes.txt"
    source.write_text("Example evidence appears here.", encoding="utf-8")
    output = tmp_path / "run.json"
    base = Path(__file__).parents[1] / "configs" / "base.yaml"
    assert load_config(base).chunk_size_tokens == 512
    assert main(["--query", "What appears?", "--document", str(source),
                 "--config", str(base), "--output", str(output)]) == 0
    run = RunRecord.model_validate_json(output.read_text(encoding="utf-8"))
    assert run.documents[0].source_name == "notes.txt"
    assert run.final_answer.trace_id == run.trace.trace_id


def test_kaggle_mode_requires_injected_models(tmp_path: Path) -> None:
    source = tmp_path / "notes.txt"
    source.write_text("Example evidence", encoding="utf-8")
    with pytest.raises(ValueError, match="requires explicit"):
        run_pipeline("What is here?", [source], config=PipelineConfig(mode="kaggle"))
