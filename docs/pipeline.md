# End-to-end pipeline (Step 10)

`run_pipeline(query, paths)` executes a fixed, inspectable graph:

```text
ingestion → routing → specialists → memory → critic → executive → validation
```

Each stage writes a `TraceEvent` with input and output IDs and timezone-aware timestamps. The complete `RunRecord` validates document, chunk, claim, Memory, Critic and final-answer links. A stage failure raises `PipelineError` with a partial trace identifying the failed stage. The CLI saves that trace beside the requested output path with a `.failed-trace.json` suffix.

Local defaults are `LexicalHashEmbedder` and `MockClaimGenerator`. The embedder uses deterministic hashed token counts, which provide a CPU-safe routing proxy rather than semantic BGE-M3 retrieval. The worker mock copies a chunk excerpt; it does not answer the query. The trace snapshot records the configuration and component class names. Real Kaggle mode requires an explicitly injected embedder and claim generator; a Kaggle setting cannot silently use local mocks.

```bash
python -m eviroute \
  --query "What did the study report?" \
  --document ./study.pdf \
  --config configs/base.yaml \
  --output ./run.json
```

Repeat `--document` to ingest more than one file. The CLI prints the provisional extractive answer and saves the complete JSON run. Use `RunRecord.model_validate_json(...)` to reload it. The API also accepts injected `Embedder`, `ClaimGenerator`, and `SupportVerifier` implementations for later GPU inference and semantic review.

The fixed graph is equivalent to an explicit state graph for this first end-to-end path. The Kaggle smoke notebook injects real embedding and language-model adapters into the same graph. It does not yet implement asynchronous worker execution, automatic Critic repair, checkpoint resume, or GPU model serving.
