import json
from pathlib import Path

import pytest

from eviroute.evaluation import load_cases
from eviroute.ingestion import ingest_document
from eviroute.position_suite import TARGET_SENTENCE, generate_position_suite


def test_position_suite_is_balanced_and_labels_fit_chunks(tmp_path: Path) -> None:
    manifest = generate_position_suite(tmp_path / "suite")
    cases = load_cases(manifest)
    design = json.loads((manifest.parent / "design.json").read_text(encoding="utf-8"))
    assert len(cases) == len(design["conditions"]) == 9
    assert {condition["whitespace_word_count"] for condition in design["conditions"]} == {3840}
    for case, condition in zip(cases, design["conditions"], strict=True):
        document = (manifest.parent / case.documents[0]).read_text(encoding="utf-8")
        assert document.count(TARGET_SENTENCE) == 1
        assert document.count("In the unrelated System-") == condition["distractor_count"]
        assert len(document[:document.index(TARGET_SENTENCE)].split()) == condition["target_word_offset_zero_based"]
        ingested = ingest_document(manifest.parent / case.documents[0])
        assert any(TARGET_SENTENCE in chunk.text for chunk in ingested.chunks)
    for level in ("none", "moderate", "dense"):
        offsets = [condition["target_word_offset_zero_based"] for condition in design["conditions"]
                   if condition["distractor_level"] == level]
        assert offsets == sorted(offsets)


def test_position_suite_refuses_to_overwrite(tmp_path: Path) -> None:
    destination = tmp_path / "suite"
    generate_position_suite(destination)
    with pytest.raises(FileExistsError, match="not empty"):
        generate_position_suite(destination)
    with pytest.raises(ValueError, match="at least 32"):
        generate_position_suite(tmp_path / "too-short", words_per_slot=10)
