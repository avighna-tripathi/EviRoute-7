# Adaptive evidence routing

`route_evidence(query, chunks, embedder, config)` produces one `RoutingDecision` per chunk. It embeds the query, every chunk, and role descriptions, normalizes all vectors, and computes cosine affinity. The full score distribution is needed for the adaptive percentile:

\[
\tau_a = \max(\tau_{\min}, \operatorname{Percentile}(S_{c_1\ldots c_n}, P))
\]

If `minimum_threshold` is `null`, only the percentile applies. Chunks scoring at or above the cutoff are selected. If a high floor would select none, the router selects the configured top `k` chunks and records `top_k_fallback` as the reason. Every decision records the chunk score, threshold, selected roles, role similarities and selection reason.

Selected chunks are compared with fixed descriptions of the five worker roles: Math, Logic, Fact, Code and Summary. The highest scoring role always receives the chunk. Additional roles are selected when their similarity passes `role_similarity_floor`, up to `max_roles_per_chunk`. Memory and Critic are downstream stages; they are not direct targets of evidence routing.

The `BgeM3Embedder` loads the model lazily through Sentence Transformers. Local tests use a fixed embedding provider and do not download a model. The current implementation scores all chunks with NumPy because the percentile requires the complete score distribution. A FAISS candidate index can be added when scale measurements justify it, provided the threshold still uses a documented, comparable score distribution. This route selector does not yet measure evidence recall: `selection_rate` is the fraction of chunks selected, and evaluation later needs gold evidence labels.

The default role descriptions and similarity floor are initial heuristics. Their effect on recall and unnecessary worker activation must be measured in the Kaggle evaluation.

Two comparison modes are also available. `fixed_top_k` selects the highest-scoring `k` chunks while keeping the same worker-role assignment rule as the adaptive router. `full_context_single_worker` sends all chunks to one configured role without computing embeddings; its recorded affinity and threshold are zero placeholders, not measured similarities. When the adaptive percentile is zero, zero-affinity chunks also pass the threshold unless `minimum_threshold` is positive. This follows the current `>=` rule and should be reported in comparisons.
