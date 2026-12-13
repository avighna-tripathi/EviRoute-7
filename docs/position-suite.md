# Controlled evidence-position suite

`examples/position_suite/` contains nine **synthetic diagnostic** cases. Each document has 48 equal-length slots and 3,840 whitespace-delimited words. The same question and answer are used throughout. The answer sentence appears in an early, middle, or late slot (approximately 4%, 48%, or 94% through the document). The distractor condition replaces 0, 8, or 24 other slots with latency statements about unrelated systems. The remaining slots contain neutral filler. The distractor locations stay fixed when the answer moves, and every case keeps the same word count.

`cases.jsonl` is accepted by the evaluation and comparison harnesses. `design.json` records the condition, target offset, distractor slots, and counting method. Word counts are whitespace based; they are **not** model-token counts. This small, templated set tests the pipeline and helps locate failures. It cannot establish the paper's long-context accuracy or generalization to natural documents.

To regenerate the included cases in a fresh directory:

```bash
python -m eviroute.position_suite --output-dir examples/position_suite-new
```

`--words-per-slot` changes document length while retaining the same 48-slot design. Use a new directory for each generation; the command refuses to overwrite nonempty directories. For a local routing diagnostic:

```bash
python -m eviroute.evaluation --dataset examples/position_suite/cases.jsonl --output-dir reports/position-local --allow-local-smoke
python -m eviroute.comparison --dataset examples/position_suite/cases.jsonl --output-dir reports/position-comparison --allow-local-smoke
```

The initial local run found the gold chunk in 7 of 9 adaptive-routing cases. It missed the middle and late targets with 24 distractors. Answer exact match was 0 of 9 because the local mock generator returns excerpts, not a task-specific numerical answer. Adaptive routing and fixed top-3 selected the same chunks on this set. Full-context routing covered the gold quote in all 9 cases, while processing all chunks. These are local proxy results, marked `diagnostic_only` in both reports. The next model-based run should use BGE-M3 and the GPU claim generator, then inspect answer quality, evidence recall, latency, and the full trace by position and distractor level.
