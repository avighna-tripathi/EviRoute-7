# Executive aggregation (Step 9)

`aggregate_answer(claims, memories, critic_results, chunks, trace_id)` returns an `ExecutiveResult`. It requires every worker claim to have exactly one Memory group and one Critic result. Only claims marked `keep` can support the final answer; a Memory group with an explicit conflict is withheld. Each answer line includes document, chunk, and page identifiers. The result also exposes candidate scores and excluded claim IDs for inspection. If no claim qualifies, it abstains with an uncertainty statement.

For each eligible Memory group, the current score is:

\[
\operatorname{logit}(p_g) = \operatorname{logit}(p_0)
  + \sum_{r \in R_g} \frac{c_r}{o_r}
    \operatorname{logit}(\rho_r)
\]

Here `p_0` is the configurable `prior_probability`, `c_r` is the selected claim confidence for role `r`, `rho_r` is that role's Memory reliability estimate (or a configured fallback), and `o_r` is the maximum number of selected roles sharing any chunk cited by that role. Only the highest-confidence claim from each role contributes a vote; all approved claim and chunk IDs remain in the output. The posterior is the logistic transform of this score. For an answer containing several groups, the reported confidence is the lowest selected group score.

This is an **uncalibrated approximation** of the paper's Bayesian aggregation equation. The prior is a placeholder, confidence and reliability have not been calibrated on labeled data, and agent responses are not conditionally independent. The chunk-overlap discount reduces one obvious source of duplicate evidence but does not solve the dependency problem. The code does not implement a Bayesian Nash Equilibrium solver or a Dec-POMDP belief update; enabling the BNE flag raises an error.

The Executive emits an extractive synthesis. It does not generate a new explanation from the documents or guarantee that its chosen groups answer the user's question. That depends on the router, workers, and later evaluation.

```python
from eviroute.executive import aggregate_answer

result = aggregate_answer(worker_claims, memory_result.records,
                          critic_results, evidence_chunks, trace_id="trace-1")
print(result.final_answer.model_dump_json(indent=2))
```
