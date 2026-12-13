# Memory stage (Step 7)

`build_memory(claims, config)` accepts the five evidence-worker outputs and returns `MemoryResult`. Each `MemoryRecord` contains every member claim ID, the chosen canonical wording, IDs supporting it, IDs explicitly conflicting with it, a tentative truth probability, and the reliability estimates of workers that voted. Evidence remains reachable through each claim ID and its source and chunk citations.

Assertions are grouped when their case-folded words match. Different phrasings are **not** assumed equivalent. An explicit `contradictions` link joins assertions into a conflict component, even if the link is one-way. Within that component, the candidate with the largest sum of supported-claim confidence becomes canonical; input order breaks ties. Only claims directly linked to that candidate are labeled conflicting. Other claims in a connected component remain in `claim_ids` without an invented support or conflict label.

The estimator uses one binary vote per role and component: support for the canonical assertion, opposition from a directly conflicting assertion, or abstention. A role that supports both sides abstains. Claim confidence weights the vote. A regularized expectation-maximization update estimates symmetric role accuracy across components, starting from `role_prior`, with `prior_strength` pseudo-observations. The posterior starts from `truth_prior`. `MemoryResult` records the final reliability values, iteration count, convergence flag, and configuration.

This is a **Dawid–Skene-style approximation**, not a validated Dawid–Skene fit: workers do not label every claim, negative votes exist only where explicit contradictions were supplied, and the canonical wording is selected from the same outputs used to estimate truth. Probabilities and reliability values are provisional ranking signals, not calibrated accuracy or ground truth. Semantic matching, calibration, and evaluation require labeled data in later steps.

Example:

```python
from eviroute.memory import build_memory

result = build_memory(worker_claims)
for record in result.records:
    print(record.model_dump_json(indent=2))
print(result.agent_reliability, result.converged)
```
