# EviRoute-7 architecture

## Purpose

EviRoute-7 is a research implementation of evidence-routed long-context reasoning. It separates document evidence selection, specialist reasoning, conflict resolution and final answer aggregation so that each stage can be measured independently.

This document freezes the Step 1 architecture. It is the contract for the implementation and for the later Kaggle experiments.

## End-to-end flow

```mermaid
flowchart LR
    D[Document] --> I[Ingestion and chunking]
    I --> E[Embeddings and provenance]
    E --> R[AEVR adaptive routing]
    R --> W[Selected specialist roles]
    W --> M[Memory and conflict resolution]
    M --> C[Critic verification]
    C --> X[Executive aggregation]
    X --> O[Cited answer and trace]
```

The router selects evidence before specialist reasoning. Memory and Critic operate after specialist claims have been produced. The Executive Agent produces the final answer from the claims, their evidence and their reliability signals.

## Components

### Ingestion and chunking

The ingestion layer accepts PDF, DOCX and TXT inputs. It extracts text and document metadata, creates token-aware chunks, and assigns stable identifiers. Every chunk must retain its document ID, page number when available, character or token offsets, and source text.

### Adaptive Evidence-Aware Vector Router

The router embeds chunks and calculates their affinity to the query or task representation. It uses the document-specific threshold:

\[
\tau_a = \max\left(\tau_{\min}, \operatorname{Percentile}(S_{c_1\ldots c_n}, P)\right)
\]

Chunks with scores at or above \(\tau_a\) are routed to one or more specialist roles. A small top-\(k\) fallback prevents an empty route when no chunk passes the threshold. The percentile, minimum floor and fallback are experiment settings, not fixed claims about every dataset.

### Specialist roles

The bounded specialist topology contains seven logical roles:

1. **Math** checks calculations, quantities and formal relationships.
2. **Logic** checks reasoning chains and implications.
3. **Fact** extracts and verifies factual claims.
4. **Code** interprets algorithms, code and technical procedures.
5. **Summary** produces concise task-relevant synthesis.
6. **Memory** groups claims and estimates support across workers.
7. **Critic** checks contradictions, missing evidence and unsupported conclusions.

The Executive Agent is separate from these seven roles. The first implementation may use one shared quantized language model with role-specific prompts. Logical separation and structured outputs matter more than loading seven independent model copies.

### Memory and conflict resolution

Memory groups equivalent claims, retains their evidence links, records contradictions and estimates reliability. The first implementation will use a Dawid–Skene-style truth estimation component. Its assumptions and learned reliability values must be logged so that they can be evaluated rather than treated as ground truth.

### Executive aggregation

The implemented Executive uses a heuristic reliability-aware Bayesian fusion score:

\[
P(y\mid x,A_1,\ldots,A_7) \propto P(y\mid x)\prod_{j=1}^{7}P(A_j\mid y,\sigma_j)
\]

The code currently uses a configurable placeholder prior and uncalibrated Memory reliability estimates. It discounts workers that cite the same chunk. It does not estimate a document-specific prior or implement the full likelihood model in the equation; those require calibration and evaluation. A complete Bayesian Nash Equilibrium solver remains a clearly labelled research extension.

## Execution modes

### Local mode

Local execution is CPU-safe. It uses mocked or small models to test schemas, chunking, routing, provenance, failure handling and aggregation. It must not require a dedicated GPU.

### Kaggle mode

Kaggle execution uses GPU inference for the real embedding and language models. The notebook will run a smoke test before the full benchmark, save checkpoints and record model, dataset and configuration versions.

## Technology decisions

- Python for the implementation.
- Pydantic for state and output contracts.
- PyMuPDF and python-docx for document extraction.
- BGE-M3 or a documented equivalent for embeddings.
- FAISS for the initial vector index.
- LangGraph or an equivalent explicit state graph for orchestration.
- Transformers, Accelerate and bitsandbytes for Kaggle inference.
- Pytest for local tests.
- JSON or Parquet traces plus SQLite metadata for reproducible inspection.

The core system does not require a Google AI API key or a ChatGPT API key. Hosted models may be added later as optional baselines or judges.

The current implementation uses an explicit fixed stage graph in `pipeline.py`. It records stage inputs, outputs, timestamps and failures without adding LangGraph as a dependency.

## Research boundary

The code and reports must distinguish:

- implemented behaviour,
- heuristic approximations,
- paper-proposed mechanisms,
- experimentally validated results.

In particular, Bayesian reliability fusion must not be described as a completed BNE solver, and expected paper outcomes must not be reported as measured results without an experiment.

## Step 1 acceptance criteria

Step 1 is complete when:

- the pipeline and agent topology are documented,
- routing and aggregation formulas are recorded,
- provenance requirements are explicit,
- local and Kaggle execution modes are separated,
- the implementation/research boundary is stated,
- and the base configuration names every tunable research setting.
