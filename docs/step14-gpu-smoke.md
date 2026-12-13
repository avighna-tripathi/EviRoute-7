# Step 14: Kaggle GPU smoke run

Date: 2026-12-13 (Asia/Calcutta)

Notebook: [private Kaggle smoke notebook](https://www.kaggle.com/code/avighnatripathi/eviroute-kaggle-smoke)

## Observed interactive result

- Repository commit: `ed6bf95899748056c2b04ff3725f4085f9332f6d`
- Accelerator: Kaggle GPU T4 x2; PyTorch reported a Tesla T4 and `2.11.0+cu130`.
- Models: `BAAI/bge-m3` and `Qwen/Qwen2.5-1.5B-Instruct`.
- BGE-M3 embedding dimension: 1024. Reported GPU memory allocation after model warmup: 3.52 GiB.
- Question: “What latency was measured?” Source: `examples/evaluation/sample.txt`, which states “The measured latency was 12 ms.”
- Final answer cited the source chunk and stated 12 ms. All seven trace stages completed: ingestion, routing, specialists, memory, critic, executive, validation.
- The run wrote `/kaggle/working/eviroute-smoke/environment.json` and `/kaggle/working/eviroute-smoke/run.json` in the interactive session.

The answer included two equivalent phrasings of the 12 ms result because Memory groups exact normalized claims, not semantic paraphrases. Both cited the same chunk. The model also required the word-aligned plain-text fallback for the specialist claims; the run records this uncertainty. This smoke result does not measure accuracy or demonstrate calibrated confidence.

## Debugging performed

The first real run failed because the model returned `uncertainty` as a list and omitted `status`. A format retry fixed the schema failure, but the model copied the question into its claim. A claim-echo guard then rejected that output. Direct role-specific prompting produced the correct short answer, so a conservative fallback was added: it cites an exact source sentence only when that sentence contains every word in the plain answer. Tests cover these observed cases. The local suite passed 61 tests before the final Kaggle run.

## Saved Kaggle version

The private notebook was submitted as version #2, named “Step 14 GPU smoke verified,” using Kaggle’s **Save & Run All** option. At the time of this report, Kaggle showed the saved version queued for GPU capacity; its background output was not yet verified. The completed interactive run above is the evidence for the observed result.
