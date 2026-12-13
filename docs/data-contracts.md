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
      "quote": "..."
    }
  ],
  "confidence": 0.82,
  "contradictions": [],
  "status": "supported"
}
```

Agents must cite the chunks used for a claim. A claim without evidence is allowed for diagnostics but must be marked unsupported.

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
