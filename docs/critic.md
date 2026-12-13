# Critic stage (Step 8)

`review_claims(claims, chunks, memories)` returns one `CriticResult` per evidence-worker claim, in input order. It checks that each citation resolves to a supplied chunk, the quote occurs in that chunk, and supplied document and page IDs match. It reads claim status, direct and reverse contradiction links, Memory conflicts, and an optional minimum Memory probability. Its action is:

- `keep`: an extractive claim passes the meaning check and has no blocking issue.
- `revise`: support is uncertain, the worker marked the claim disputed, or an unresolved contradiction or Memory conflict exists.
- `reject`: evidence or links are invalid, the worker marked the claim unsupported, or a supplied verifier finds a semantic mismatch.

The default `ExactQuoteVerifier` confirms only a claim identical to a cited quote or the local mock's “The source excerpt states: …” template. Other claims receive `semantic_support_unverified` and are sent for revision. This is deliberately conservative: matching a quote in a document does not prove that an interpretation follows from it. A model-based or human verifier can implement `SupportVerifier` and return `supported`, `unsupported`, or `unknown`. The model verifier's quality will need separate evaluation.

The Critic is one pass. It records `repair_required` but does not rewrite claims or run an automatic correction loop. `correction_loop: true` is rejected until that loop is implemented. Memory probabilities remain uncalibrated, so the default `minimum_memory_probability` is `null`.

```python
from eviroute.critic import review_claims

results = review_claims(worker_claims, evidence_chunks, memory_result.records)
for result in results:
    print(result.model_dump_json(indent=2))
```
