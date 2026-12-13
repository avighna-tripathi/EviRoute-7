# Evaluation harness (Step 11)

The evaluation harness reads one JSON object per line. Each case names local document files relative to the manifest, a question, accepted reference answers, and optional gold evidence excerpts. An unanswerable case sets `answerable: false` and has no reference answers. Source filenames must be unique within a case. A gold quote must fit inside at least one extracted chunk of the named source, on the named page when supplied; otherwise evaluation stops so a bad label cannot silently lower recall.

```json
{"case_id":"latency-demo","query":"What latency was measured?","documents":["sample.txt"],"reference_answers":["12 ms"],"gold_evidence":[{"source_name":"sample.txt","quote":"12 ms"}]}
```

Run the included synthetic case:

```bash
python -m eviroute.evaluation --dataset examples/evaluation/cases.jsonl --output-dir reports/local-smoke --allow-local-smoke
```

The command saves a validated `case_id.run.json` for each completed case, a `case_id.failed-trace.json` for each pipeline failure, and `report.json`. It refuses to overwrite an existing report; use a new output directory for a new experiment. The report records a fingerprint of the case records and source file bytes, the pipeline configuration snapshot, individual scores and aggregate means. Failures count as zero for answer metrics and are reported separately. Evidence means include only completed cases with gold evidence; a missing gold label produces `null`, not zero.

**Answer metrics:** exact match compares lowercase word tokens after removing inline citation brackets. Token F1 is the best overlap with any accepted reference. An unanswerable case scores one only when `FinalAnswer.abstained` is true.

**Evidence metrics:** routing and final-answer precision measure the fraction of selected chunks that contain a gold quote. Recall measures the fraction of gold quotes covered by at least one selected chunk. Overlapping chunks can each count as relevant. Metrics also report selected chunk count, distinct worker activations, summed stage latency, abstention rate and failure rate.

Local lexical routing and mock workers require `--allow-local-smoke`. Such reports are marked `diagnostic_only`, even if a synthetic reference happens to match mock output. The included case checks the harness and provenance, not the paper's claimed accuracy. Actual benchmark selection, licenses, dataset versions, GPU model configuration, answer quality and calibration remain to be completed on Kaggle. Token usage is not measured in local mode.

For a controlled answer-position and distractor diagnostic, see [the nine-case position suite](position-suite.md).
