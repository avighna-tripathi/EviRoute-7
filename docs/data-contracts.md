# EviRoute-7 data contracts

The pipeline passes structured records between stages. These contracts keep evidence traceable and make local mocks interchangeable with Kaggle model calls.

## Document

```json
{
  "document_id": "doc-001",
  "source_name": "example.pdf",
  "source_type": "pdf",
  "metadata": {},
  "chunks": ["doc-001-chunk-0001"]
}
```

Required fields:

- `document_id`: stable identifier for the source document.
- `source_name`: original filename or dataset identifier.
- `source_type`: input format.
- `metadata`: document-level metadata such as title or author.
- `chunks`: ordered chunk IDs belonging to the document.

## Evidence chunk

```json
{
  "chunk_id": "doc-001-chunk-0001",
  "document_id": "doc-001",
  "page_number": 2,
  "start_offset": 1200,
  "end_offset": 2500,
  "text": "...",
  "embedding_ref": "faiss:42"
}
```

Chunk IDs must remain stable across routing, agent calls, memory records and final citations.

## Routing decision

```json
{
  "chunk_id": "doc-001-chunk-0001",
  "affinity": 0.81,
  "adaptive_threshold": 0.74,
  "selected": true,
  "roles": ["fact", "summary"],
  "route_reason": "above_percentile_threshold"
}
```

The router must record the score, threshold, selection decision, selected roles and fallback reason when a fallback is used.

## Specialist claim

```json
{
  "claim_id": "claim-0001",
  "agent_role": "fact",
  "claim": "...",
  "evidence": [
    {
      "chunk_id": "doc-001-chunk-0001",
      "document_id": "doc-001",
      "page_number": 2,
      "quote": "..."
    }
  ],
  "confidence": 0.82,
  "uncertainty": "...",
  "contradictions": [],
  "status": "supported"
}
```

Agents must cite the chunks used for a claim. Source document and page identifiers may be supplied on each citation and must match the cited chunk. A claim without evidence is allowed for diagnostics but must be marked unsupported. `uncertainty` is optional for model outputs and explicit for the local mock.

## Memory record

```json
{
  "memory_id": "memory-0001",
  "claim_ids": ["claim-0001", "claim-0007"],
  "canonical_claim": "...",
  "supporting_claim_ids": ["claim-0001"],
  "conflicting_claim_ids": ["claim-0007"],
  "truth_probability": 0.76,
  "agent_reliability": {
    "fact": 0.84,
    "summary": 0.68
  }
}
```

Memory must retain both supporting and conflicting claims. It must not silently discard disagreement.

## Critic result

The Critic returns one decision per worker claim. `supported` means that the current verifier found adequate support and no blocking issue; it is not a measured truth label. `issues` contains machine-readable reasons such as `quote_not_in_chunk:c1`, `explicit_contradiction`, or `semantic_support_unverified`. `repair_required` is true for `revise` and false for `keep` or `reject`.

```json
{
  "claim_id": "claim-0001",
  "supported": true,
  "issues": [],
  "repair_required": false,
  "recommended_action": "keep"
}
```

## Final answer

```json
{
  "answer": "...",
  "confidence": 0.79,
  "supporting_claim_ids": ["claim-0001"],
  "supporting_chunk_ids": ["doc-001-chunk-0001"],
  "uncertainties": [],
  "trace_id": "trace-0001"
}
```

The final answer must be traceable back to claims and source chunks. Confidence is a reported estimate, not a guarantee of correctness.
In the current Executive, confidence is an uncalibrated heuristic fusion score. A final answer with no Critic-approved claims abstains and lists its uncertainty.
`abstained` explicitly marks a decision not to answer. The evaluator uses this flag when scoring unanswerable cases; missing citations alone do not count as an abstention.

## Execution trace and complete run

`TraceEvent` records the stage, status, timezone-aware start and end times, input and output IDs, and any error. `ExecutionTrace` stores the query, document IDs, events and configuration snapshot under the final answer's `trace_id`.
An unsuccessful run can have an empty `document_ids` list if ingestion failed before any document was accepted. A completed `RunRecord` still requires at least one document and matching trace IDs.

`RunRecord` bundles documents, chunks, routes, specialist claims, Memory records, Critic results, final answer and trace. Its validation checks that references resolve within the run, evidence quotes occur in their cited chunks, and the final answer's chunk citations come from its supporting claims. This check runs before a result is saved or evaluated.

The Python definitions are in [`src/eviroute/schemas.py`](../src/eviroute/schemas.py). PDF page numbers start at 1. Character offsets start at 0 and use an exclusive end offset. TXT or DOCX content without a reliable page number uses `null`.
