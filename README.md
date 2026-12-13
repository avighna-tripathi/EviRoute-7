# EviRoute-7

A research implementation of evidence-routed long-context reasoning.

The repository is being rebuilt from a clean baseline. A CPU-safe end-to-end pipeline connects ingestion, routing, specialists, Memory, Critic and Executive. An evaluation harness and a Kaggle GPU smoke notebook are included; the full benchmark remains a later stage.

## Current architecture

```text
Ingestion → chunking → embeddings → AEVR routing
→ seven specialist roles → Memory → Critic
→ Executive aggregation → cited answer and trace
```

The seven logical specialist roles are Math, Logic, Fact, Code, Summary, Memory and Critic. The Executive Agent is a separate final aggregation stage.

## Repository guide

- [`docs/architecture.md`](docs/architecture.md): system design, formulas and research boundary.
- [`docs/data-contracts.md`](docs/data-contracts.md): records exchanged between pipeline stages.
- [`configs/base.yaml`](configs/base.yaml): initial local and Kaggle configuration.
- [`src/eviroute/schemas.py`](src/eviroute/schemas.py): validated records shared by pipeline stages.
- [`src/eviroute/ingestion.py`](src/eviroute/ingestion.py): PDF, DOCX and TXT extraction with traceable chunks.
- [`docs/ingestion.md`](docs/ingestion.md): extraction, tokenization and provenance details.
- [`src/eviroute/routing.py`](src/eviroute/routing.py): cosine embedding scores, adaptive threshold and role selection.
- [`docs/routing.md`](docs/routing.md): routing behaviour and current research limits.
- [`src/eviroute/agents.py`](src/eviroute/agents.py): seven role prompts, a shared generator interface and selective worker execution.
- [`docs/agents.md`](docs/agents.md): specialist outputs and the mock/model boundary.
- [`src/eviroute/memory.py`](src/eviroute/memory.py): claim grouping, conflict retention and regularized reliability estimation.
- [`docs/memory.md`](docs/memory.md): Memory assumptions, estimator and limits.
- [`src/eviroute/critic.py`](src/eviroute/critic.py): conservative claim review and structured repair decisions.
- [`docs/critic.md`](docs/critic.md): Critic checks and verifier limits.
- [`src/eviroute/executive.py`](src/eviroute/executive.py): cited answer synthesis and heuristic reliability fusion.
- [`docs/executive.md`](docs/executive.md): aggregation formula, safeguards and limits.
- [`src/eviroute/pipeline.py`](src/eviroute/pipeline.py): explicit stage graph, local embedding proxy and execution trace.
- [`docs/pipeline.md`](docs/pipeline.md): end-to-end local run and failure trace behaviour.
- [`src/eviroute/evaluation.py`](src/eviroute/evaluation.py): JSONL evaluation cases, answer and evidence metrics, saved reports.
- [`docs/evaluation.md`](docs/evaluation.md): case format, metric definitions and diagnostic boundaries.
- [`docs/position-suite.md`](docs/position-suite.md): controlled answer-position and distractor cases, with local diagnostic results.
- [`src/eviroute/comparison.py`](src/eviroute/comparison.py): paired adaptive, fixed-top-k and full-context comparisons.
- [`docs/comparison.md`](docs/comparison.md): baseline definitions and fair comparison limits.
- [`src/eviroute/gpu_models.py`](src/eviroute/gpu_models.py): shared Transformers model backend and structured claim/verifier adapters.
- [`notebooks/eviroute_kaggle_smoke.ipynb`](notebooks/eviroute_kaggle_smoke.ipynb): Kaggle GPU smoke run.
- [`docs/kaggle.md`](docs/kaggle.md): Kaggle setup, model choices and current limits.
- [`pyproject.toml`](pyproject.toml): package metadata and test configuration.
- [`requirements-local.txt`](requirements-local.txt): lightweight local development setup.
- [`requirements-kaggle.txt`](requirements-kaggle.txt): GPU-oriented Kaggle dependencies.

## Local setup

```bash
python -m venv .venv
python -m pip install -r requirements-local.txt
python -m pytest
```

Run a local document through the pipeline:

```bash
python -m eviroute --query "What does the document report?" --document path/to/document.pdf --config configs/base.yaml --output run.json
```

The command saves the full validated run and trace to `run.json`. Local mode uses lexical hash embeddings and mock specialist extraction. It checks the pipeline and provenance; it does not provide a model-generated research answer. Kaggle mode will run real GPU models and benchmark experiments. The core implementation does not require a Google AI or ChatGPT API key.

Run the synthetic evaluation smoke test:

```bash
python -m eviroute.evaluation --dataset examples/evaluation/cases.jsonl --output-dir reports/local-smoke --allow-local-smoke
```

Its scores are marked `diagnostic_only`; they are not research results.

Compare the proposed router with two local baselines:

```bash
python -m eviroute.comparison --dataset examples/evaluation/cases.jsonl --output-dir reports/compare-smoke --chunk-size-tokens 8 --chunk-overlap-tokens 0 --fixed-top-k 2 --minimum-threshold 0.01 --allow-local-smoke
```

For the GPU smoke run, open [`notebooks/eviroute_kaggle_smoke.ipynb`](notebooks/eviroute_kaggle_smoke.ipynb) in Kaggle and follow [`docs/kaggle.md`](docs/kaggle.md).
