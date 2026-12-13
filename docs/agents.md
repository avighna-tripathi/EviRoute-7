# Specialist agents (Step 6)

Seven logical roles have separate instructions: Math, Logic, Fact, Code, Summary, Memory and Critic. `SpecialistAgent` validates a shared `GeneratedClaim` response and attaches a stable claim ID and role. Each response includes a claim, exact evidence quotes, chunk and source IDs, confidence, uncertainty, contradiction IDs, and support status. A quoted span must occur in a supplied chunk; supplied document and page IDs must match that chunk.

`run_routed_workers` activates only the five evidence roles assigned by the router. It groups all assigned chunks for each role into one call. Memory and Critic use the same specialist interface but are downstream roles; their conflict-resolution and verification logic are scheduled for Steps 7 and 8. The Executive remains a separate final-answer stage.

`MockClaimGenerator` is deterministic and CPU-safe. It copies a source excerpt, gives it a neutral 0.5 confidence, and states that no reasoning was performed. It is useful for inspecting routing and provenance locally, but its output is not a research result or a meaningful answer to the query. A real local or Kaggle language model can implement the `ClaimGenerator` interface while retaining the same validation boundary.

Minimal local example:

```python
from eviroute.agents import MockClaimGenerator, SpecialistAgent
from eviroute.schemas import AgentRole, EvidenceChunk

chunk = EvidenceChunk(chunk_id="c1", document_id="d1", start_offset=0,
                      end_offset=16, text="Example evidence")
claim = SpecialistAgent(AgentRole.FACT, MockClaimGenerator()).run(
    "What is in the source?", [chunk]
)
print(claim.model_dump_json(indent=2))
```
