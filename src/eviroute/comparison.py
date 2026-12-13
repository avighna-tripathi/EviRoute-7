"""Paired routing comparisons against the proposed adaptive method."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from eviroute.agents import ClaimGenerator
from eviroute.critic import SupportVerifier
from eviroute.evaluation import EvaluationCase, EvaluationReport, load_cases, run_evaluation
from eviroute.pipeline import Embedder, PipelineConfig, load_config
from eviroute.schemas import Record


METHODS = ("adaptive_percentile", "fixed_top_k", "full_context_single_worker")
PAIRED_METRICS = (
    "exact_match", "token_f1", "route_evidence_precision", "route_evidence_recall",
    "final_evidence_precision", "final_evidence_recall", "selected_chunks",
    "worker_activations",
)


class ComparisonReport(Record):
    generated_at: datetime
    dataset_fingerprint: str
    diagnostic_only: bool
    proposed_method: str = "adaptive_percentile"
    method_reports: dict[str, str]
    proposed_minus_baseline: dict[str, dict[str, float | None]]
    paired_case_counts: dict[str, dict[str, int]]


def _paired_delta(
    proposed: EvaluationReport, baseline: EvaluationReport,
) -> tuple[dict[str, float | None], dict[str, int]]:
    if proposed.dataset_fingerprint != baseline.dataset_fingerprint:
        raise ValueError("comparison reports must use the same case set")
    proposed_cases = {score.case_id: score for score in proposed.scores}
    baseline_cases = {score.case_id: score for score in baseline.scores}
    if set(proposed_cases) != set(baseline_cases):
        raise ValueError("comparison reports must contain the same case IDs")
    deltas: dict[str, float | None] = {}
    counts: dict[str, int] = {}
    for metric in PAIRED_METRICS:
        differences = []
        for case_id, proposed_score in proposed_cases.items():
            baseline_score = baseline_cases[case_id]
            if (metric not in {"exact_match", "token_f1"}
                    and (proposed_score.failed_stage or baseline_score.failed_stage)):
                continue
            left = getattr(proposed_score, metric)
            right = getattr(baseline_score, metric)
            if left is not None and right is not None:
                differences.append(float(left) - float(right))
        deltas[metric] = sum(differences) / len(differences) if differences else None
        counts[metric] = len(differences)
    return deltas, counts


def run_comparison(
    cases: Sequence[EvaluationCase], dataset_root: str | Path, output_dir: str | Path,
    *, config: PipelineConfig = PipelineConfig(), embedder: Embedder | None = None,
    generator: ClaimGenerator | None = None, verifier: SupportVerifier | None = None,
    allow_local_smoke: bool = False,
) -> ComparisonReport:
    """Run proposed and baseline routers on identical cases and stage settings."""

    destination = Path(output_dir)
    if (destination / "comparison.json").exists():
        raise FileExistsError("comparison already exists; choose a new output directory")
    reports: dict[str, EvaluationReport] = {}
    for method in METHODS:
        method_config = replace(config, routing=replace(config.routing, method=method))
        reports[method] = run_evaluation(
            cases, dataset_root, destination / method, config=method_config,
            embedder=embedder, generator=generator, verifier=verifier,
            allow_local_smoke=allow_local_smoke,
        )
    proposed = reports["adaptive_percentile"]
    differences: dict[str, dict[str, float | None]] = {}
    counts: dict[str, dict[str, int]] = {}
    for method in METHODS[1:]:
        differences[method], counts[method] = _paired_delta(proposed, reports[method])
    report = ComparisonReport(
        generated_at=datetime.now(timezone.utc), dataset_fingerprint=proposed.dataset_fingerprint,
        diagnostic_only=any(item.diagnostic_only for item in reports.values()),
        method_reports={method: str(Path(method) / "report.json") for method in METHODS},
        proposed_minus_baseline=differences, paired_case_counts=counts,
    )
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "comparison.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare EviRoute-7 routing methods")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", help="Optional pipeline YAML configuration")
    parser.add_argument("--allow-local-smoke", action="store_true")
    parser.add_argument("--chunk-size-tokens", type=int, help="Override document chunk size")
    parser.add_argument("--chunk-overlap-tokens", type=int, help="Override chunk overlap")
    parser.add_argument("--fixed-top-k", type=int, help="Override fixed-top-k baseline size")
    parser.add_argument("--minimum-threshold", type=float,
                        help="Override adaptive minimum cosine threshold")
    arguments = parser.parse_args(argv)
    dataset = Path(arguments.dataset)
    cases = load_cases(dataset)
    config = load_config(arguments.config) if arguments.config else PipelineConfig()
    if arguments.chunk_size_tokens is not None or arguments.chunk_overlap_tokens is not None:
        config = replace(
            config,
            chunk_size_tokens=(arguments.chunk_size_tokens if arguments.chunk_size_tokens is not None
                               else config.chunk_size_tokens),
            chunk_overlap_tokens=(arguments.chunk_overlap_tokens if arguments.chunk_overlap_tokens is not None
                                  else config.chunk_overlap_tokens),
        )
    if arguments.fixed_top_k is not None:
        config = replace(config, routing=replace(config.routing, fixed_top_k=arguments.fixed_top_k))
    if arguments.minimum_threshold is not None:
        config = replace(config, routing=replace(config.routing,
                                                minimum_threshold=arguments.minimum_threshold))
    report = run_comparison(cases, dataset.parent, arguments.output_dir,
                            config=config, allow_local_smoke=arguments.allow_local_smoke)
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
