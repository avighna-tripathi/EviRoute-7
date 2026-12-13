"""CPU-safe local command line entry point."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from eviroute.pipeline import PipelineError, load_config, run_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local EviRoute-7 pipeline")
    parser.add_argument("--query", required=True)
    parser.add_argument("--document", action="append", required=True,
                        help="PDF, DOCX, or TXT path; repeat for multiple documents")
    parser.add_argument("--config", help="Optional YAML configuration path")
    parser.add_argument("--output", default="eviroute-run.json", help="Complete run JSON path")
    arguments = parser.parse_args(argv)
    output = Path(arguments.output)
    try:
        config = load_config(arguments.config) if arguments.config else None
        options = {"config": config} if config is not None else {}
        run = run_pipeline(arguments.query, arguments.document, **options)
    except PipelineError as exc:
        failure_path = output.with_suffix(".failed-trace.json")
        failure_path.parent.mkdir(parents=True, exist_ok=True)
        failure_path.write_text(exc.trace.model_dump_json(indent=2), encoding="utf-8")
        print(f"{exc}\nFailure trace: {failure_path}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"Cannot start pipeline: {exc}", file=sys.stderr)
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    print(run.final_answer.answer)
    print(f"\nFull run: {output}")
    print("Local mode uses lexical routing and mock specialist extraction.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
