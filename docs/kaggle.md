# Kaggle GPU smoke path (Step 13)

The [Kaggle notebook](../notebooks/eviroute_kaggle_smoke.ipynb) checks CUDA, clones the GitHub repository into `/kaggle/working` (or copies an attached repository snapshot), installs [`requirements-kaggle.txt`](../requirements-kaggle.txt), loads the models, runs the existing pipeline on the small included text sample, and saves `run.json` or `failed-trace.json` with an `environment.json` file. Kaggle Notebook settings must select a GPU accelerator. The first online run also needs Internet access to fetch the repository and model weights; offline runs require attached local copies of both models and the repository.

The smoke configuration is [`configs/kaggle-smoke.yaml`](../configs/kaggle-smoke.yaml). It uses BGE-M3 for dense embeddings and Qwen2.5-1.5B-Instruct for one shared causal language model. Five routed evidence roles get distinct prompts through `TransformersClaimGenerator`; the same model can perform the optional Critic entailment check through `TransformersSupportVerifier`. Memory and Executive remain the explicit stages already implemented. The notebook logs the resolved repository commit, package versions, GPU name, and model names. These public models do not require a Google AI or ChatGPT API key.

The model adapter requires a single JSON claim with exact quoted evidence and a valid chunk ID. Invalid JSON, a fabricated quote, or a prompt over the configured `max_input_tokens` limit fails the specialist stage and saves a trace. It never silently truncates routed evidence. The Critic verifier returns `supported`, `unsupported`, or `unknown`; it uses the same model and may share its biases. Its judgment is not an independent ground-truth label.

To run offline, attach the repository and model snapshots as Kaggle inputs and set these environment variables before the notebook's setup cell:

```text
EVIR_REPO_DIR=/kaggle/input/<attached-repository-directory>
EVIR_EMBEDDING_PATH=/kaggle/input/<attached-bge-m3-directory>
EVIR_LM_PATH=/kaggle/input/<attached-qwen-directory>
EVIR_LOCAL_FILES_ONLY=1
```

This is a **GPU smoke path**, not a measured result from Kaggle. It has been checked locally with fake backends and notebook syntax validation; actual model downloads, memory use, JSON adherence and answer quality must be observed in a Kaggle GPU session. Semantic paraphrase grouping, cross-worker contradiction discovery, confidence calibration, full benchmark datasets and BNE/Dec-POMDP mechanisms remain outside this step.

Model and platform references: [Kaggle Notebook documentation](https://www.kaggle.com/docs/notebooks), [BGE-M3 model card](https://huggingface.co/BAAI/bge-m3), [Qwen2.5-1.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), [Transformers chat template guide](https://huggingface.co/docs/transformers/chat_templating).
