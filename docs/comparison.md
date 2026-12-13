# Baseline comparison (Step 12)

`run_comparison` evaluates three routing modes on the same case manifest, documents, chunking, generator, Critic and Executive settings:

1. `adaptive_percentile`: the proposed adaptive evidence router.
2. `fixed_top_k`: a fixed number of highest-scoring chunks, with the same role-selection rule as the proposed router. This isolates the selection threshold more closely.
3. `full_context_single_worker`: every chunk goes to one configured role (Summary by default). This is an end-to-end simple baseline; it changes worker topology as well as routing.

Each method receives a complete Step 11 report and run traces. `comparison.json` records the shared dataset fingerprint, report paths, and paired mean differences defined as **adaptive minus baseline**. Answer metrics include failed cases as zero. Evidence and efficiency differences use only cases completed by both methods, with the paired case count recorded for every metric. A negative difference in selected chunks or worker activations means the adaptive method used fewer of them; it does not by itself prove better answer quality.

Run the included multi-chunk smoke comparison:

```bash
python -m eviroute.comparison \
  --dataset examples/evaluation/cases.jsonl \
  --output-dir reports/compare-smoke \
  --chunk-size-tokens 8 \
  --chunk-overlap-tokens 0 \
  --fixed-top-k 2 \
  --minimum-threshold 0.01 \
  --allow-local-smoke
```

The `0.01` floor prevents zero-affinity chunks from passing a zero percentile threshold in this lexical smoke case. It is a demonstration setting, not a tuned research value. Output directories are not overwritten. Local mock reports remain `diagnostic_only`, and the one-case example cannot establish statistical significance.

Latency is saved in each method report but excluded from paired difference claims here. A lazily loaded GPU model can make the first method pay model-load time while later methods reuse the loaded model. GPU comparisons need a documented warmup and controlled order. The full-context baseline also avoids embedding computation, so its cost and topology differ intentionally. Model versions, dataset versions, repeated runs, and confidence intervals belong in the later Kaggle experiment.
