"""Generate controlled, synthetic evidence-position evaluation cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eviroute.evaluation import EvaluationCase, GoldEvidence


TARGET_SENTENCE = "In the EviRoute-7 run, the measured latency was 12 ms."
QUESTION = "What measured latency was reported for EviRoute-7?"
POSITIONS = {"early": 2, "middle": 23, "late": 45}
DISTRACTOR_LEVELS = {"none": 0, "moderate": 8, "dense": 24}
MODERATE_SLOTS = (5, 11, 17, 21, 27, 33, 39, 43)
DENSE_SLOTS = MODERATE_SLOTS + tuple(
    slot for slot in range(48)
    if slot not in POSITIONS.values() and slot not in MODERATE_SLOTS
)[:16]


def _slot_text(slot: int, prefix: str, words_per_slot: int) -> str:
    filler = (
        f"Archive section {slot:02d} records routine filing procedures, inventory checks, "
        "and background notes for an unrelated collection."
    ).split()
    words = prefix.split()
    if len(words) > words_per_slot:
        raise ValueError("words_per_slot is too small for the evidence sentence")
    while len(words) < words_per_slot:
        words.extend(filler[:words_per_slot - len(words)])
    return " ".join(words)


def generate_position_suite(output_dir: str | Path, *, words_per_slot: int = 80) -> Path:
    """Write nine equal-length documents and an evaluation manifest.

    Word counts use whitespace splitting, not model tokenization. Distractor
    slots are fixed across answer positions, so only the target slot changes
    within each density level.
    """

    if words_per_slot < 32:
        raise ValueError("words_per_slot must be at least 32")
    destination = Path(output_dir)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("position suite output directory is not empty")
    destination.mkdir(parents=True, exist_ok=True)
    cases: list[EvaluationCase] = []
    conditions: list[dict[str, object]] = []
    for level, distractor_count in DISTRACTOR_LEVELS.items():
        distractor_slots = DENSE_SLOTS[:distractor_count]
        for position, target_slot in POSITIONS.items():
            case_id = f"position-{position}-{level}"
            source_name = f"{case_id}.txt"
            slots = []
            for slot in range(48):
                prefix = ""
                if slot == target_slot:
                    prefix = TARGET_SENTENCE
                elif slot in distractor_slots:
                    prefix = (
                        f"In the unrelated System-{slot:02d} run, the measured "
                        f"latency was {30 + slot} ms."
                    )
                slots.append(_slot_text(slot, prefix, words_per_slot))
            document = "\n\n".join(slots) + "\n"
            (destination / source_name).write_text(document, encoding="utf-8")
            cases.append(EvaluationCase(
                case_id=case_id, query=QUESTION, documents=[source_name],
                reference_answers=["12 ms"],
                gold_evidence=[GoldEvidence(source_name=source_name, quote=TARGET_SENTENCE)],
            ))
            conditions.append({
                "case_id": case_id,
                "target_position": position,
                "target_slot_zero_based": target_slot,
                "target_word_offset_zero_based": target_slot * words_per_slot,
                "target_fraction_of_document": target_slot / 48,
                "distractor_level": level,
                "distractor_count": distractor_count,
                "distractor_slots_zero_based": list(distractor_slots),
                "whitespace_word_count": len(document.split()),
            })
    manifest = destination / "cases.jsonl"
    manifest.write_text(
        "".join(case.model_dump_json() + "\n" for case in cases), encoding="utf-8"
    )
    (destination / "design.json").write_text(json.dumps({
        "kind": "synthetic_diagnostic",
        "question": QUESTION,
        "target_sentence": TARGET_SENTENCE,
        "slots_per_document": 48,
        "words_per_slot": words_per_slot,
        "word_count_method": "whitespace_split",
        "conditions": conditions,
    }, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic position/distractor cases")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--words-per-slot", type=int, default=80)
    arguments = parser.parse_args(argv)
    print(generate_position_suite(arguments.output_dir, words_per_slot=arguments.words_per_slot))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
