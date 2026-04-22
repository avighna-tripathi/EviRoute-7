# EviRoute

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LangGraph](https://img.shields.io/badge/Framework-LangGraph-green)
![Architecture](https://img.shields.io/badge/Architecture-Hierarchical%20Multi-Agent-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

<<<<<<< HEAD
**HEMA-NET-AI** is a research-oriented Python project  that explores long-context reasoning through a **Hierarchical Multi-Agent Network** built on top of **LangGraph**. The system is designed for scenarios where standard single-agent LLM inference degrades over extremely long inputs, particularly in the regime of **100k-token context reasoning**.
=======
**EviRoute** is a research-oriented Python project by **Avighna Tripathi** that explores long-context reasoning through a **Hierarchical Multi-Agent Network** built on top of **LangGraph**. The system is designed for scenarios where standard single-agent LLM inference degrades over extremely long inputs, particularly in the regime of **100k-token context reasoning**.
>>>>>>> 0d6f5a9 (Rename HMA to EviRoute across codebase and docs)

## Abstract

Large Language Models often exhibit performance degradation when asked to reason over very large contexts. As prompt length increases, systems can suffer from retrieval noise, incomplete evidence selection, contradiction propagation, and coordination inefficiencies. Naive chain-of-thought expansion or large unstructured agent swarms frequently introduce additional epistemic misalignment rather than resolving it.

EviRoute addresses this problem with a **three-phase Hierarchical Multi-Agent Network**:

1. **Adaptive Evidence-Aware Vector Router (AEVR)** reduces the effective reasoning burden by routing only the most relevant document slices to specialized agents.
2. **Bounded Specialized Agents** provide parallel but disciplined reasoning over routed evidence, while a dedicated **Memory Agent** performs conflict resolution through a truth-discovery mechanism.
3. **Executive Aggregation via Bayesian Nash Equilibrium (BNE)** combines resolved evidence into a final answer using reliability-calibrated probabilistic aggregation rather than naive majority voting.

The result is a modular, stateful architecture for long-context reasoning that is structured, inspectable, and designed for extension into more rigorous research pipelines.

## Architecture

### Phase 1: Adaptive Evidence-Aware Vector Router (AEVR)

The AEVR stage is responsible for **document ingestion, chunking, embedding, and adaptive routing**.

- Long documents are split into bounded slices of approximately **4,000 tokens**.
- Each slice is embedded into dense vector space using **`BAAI/bge-m3`** via `sentence-transformers`.
- Instead of relying on a fixed routing threshold, the router computes a **document-specific adaptive threshold** from the percentile distribution of chunk-to-agent affinities.
- A chunk may be routed to multiple downstream agents, or to none, depending on its affinity profile.

This phase reduces irrelevant context pressure before higher-cost reasoning begins.

### Phase 2: Bounded Specialized Agents + Memory Agent

The second layer uses a bounded set of specialized workers to avoid the coordination tax of uncontrolled swarms.

**Specialized agents**

- **Math**: quantitative reasoning, formulas, numerical consistency
- **Logic**: entailment, contradiction detection, deductive coherence
- **Fact**: grounded factual extraction and evidence support
- **Code**: algorithmic interpretation, implementation implications, software behavior
- **Summary**: concise abstraction of evidence without unsupported expansion
- **Critic**: reserved for adversarial review and stress-testing

**Memory Agent**

- The **Memory Agent** acts as an **Active Conflict Resolution Engine**.
- It reviews outputs from the parallel workers and identifies contradictory claims about the same entity or logical proposition.
- Conflicts are resolved using a simplified **Dawid-Skene-style truth discovery procedure**, where each agent's confidence is weighted by its calibrated historical reliability `sigma_j`.

This phase enables parallel specialization without allowing contradictions to silently propagate downstream.

### Phase 3: Executive Aggregation via Bayesian Nash Equilibrium (BNE)

The final stage aggregates resolved evidence into a coherent answer.

- The **Executive Agent** begins with a prior over candidate answers conditioned on the original query.
- It updates that prior using reliability-calibrated evidence likelihoods derived from the Memory Agent's resolved outputs.
- Instead of plain summarization or majority voting, EviRoute approximates a **Bayesian Nash Equilibrium-style aggregation**, where the final answer is influenced by the historical trustworthiness of contributing agents.

This design treats final-answer generation as a structured probabilistic synthesis problem rather than a purely stylistic summarization task.

## Repository Structure

The current implementation in this repository is organized as follows:

```text
EviRoute/
|-- .gitignore
|-- requirements.txt
|-- README.md
|-- eviroute_ingestion.py
|-- aevr.py
|-- langgraph_foundation.py
|-- eviroute_graph.py
|-- integration_harness.py
`-- test_run.py
```

### Conceptual module mapping

If you prefer to reason about the architecture in a more paper-like decomposition, the current files correspond approximately to the following conceptual components:

- `aevr_router.py` -> `aevr.py`
- `agents.py` -> `langgraph_foundation.py`
- `memory_engine.py` -> `langgraph_foundation.py`
- `executive.py` -> `langgraph_foundation.py`
- `main_graph.py` -> `eviroute_graph.py`

## Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/avighna-tripathi/HEMA-NET-AI.git
cd HEMA-NET-AI
```

### 2. Create a virtual environment

**Windows**

```powershell
python -m venv venv
.\venv\Scripts\activate
```

**macOS / Linux**

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

If you use local inference, create a `.env` file only if your runtime stack expects one. For most local OpenAI-compatible setups, you may configure:

```env
OPENAI_API_BASE=http://localhost:11434/v1
OPENAI_API_KEY=ollama
OPENAI_MODEL=llama3.1
```

Depending on your launcher, you may also store LangSmith keys locally for tracing:

```env
LANGSMITH_API_KEY=your_langsmith_key_here
LANGCHAIN_TRACING_V2=true
```

### 5. Run a local Llama 3.1 model with Ollama

Install [Ollama](https://ollama.com/) and pull a Llama 3.1 model:

```bash
ollama pull llama3.1
```

Start the model server:

```bash
ollama serve
```

If you are using an OpenAI-compatible bridge or local endpoint, ensure your application points to the correct base URL. The current project code is written around a **local OpenAI-compatible interface** and can be configured through environment variables.

### 6. Optional: Run on Kaggle with fallback mode

If you are running inside **Kaggle**, you do not need to keep the Ollama path. The project now supports a lightweight fallback mode for notebook execution.

Set:

```bash
export EVIROUTE_LLM_MODE=mock
```

Or in a Kaggle notebook cell:

```python
import os
os.environ["EVIROUTE_LLM_MODE"] = "mock"
```

In this mode:

- the LangGraph workflow still runs end to end
- worker agents produce deterministic structured mock responses
- the Executive Agent still performs posterior-style aggregation and synthesis
- no local Ollama server is required

This is useful for architecture validation, state tracing, and debugging in Kaggle or other notebook environments. For realistic model behavior, switch back to the default Ollama/OpenAI-compatible path.

## Usage

### Run the full LangGraph pipeline

```bash
python eviroute_graph.py
```

This executes the assembled graph with a mock document and query, then prints state updates and the final graph state.

### Run the detailed streaming test harness

```bash
python test_run.py
```

This script is recommended for inspection and debugging because it prints:

- which agents receive routed chunks
- worker outputs from each active node
- when the Memory Agent detects and resolves conflicts
- the final answer synthesized by the Executive Agent

### Run the ingestion-to-routing integration harness

```bash
python integration_harness.py
```

This lightweight script validates the early pipeline from document processing through AEVR routing.

## Implementation Notes

- **Core framework**: `langgraph`, `langchain-core`, `langchain-openai`
- **Embedding stack**: `sentence-transformers` with `BAAI/bge-m3`
- **Numerical operations**: `numpy`
- **State orchestration**: `TypedDict`-based graph state with LangGraph node updates
- **Conflict resolution**: simplified Dawid-Skene-style truth discovery
- **Final aggregation**: reliability-calibrated posterior synthesis inspired by Bayesian Nash Equilibrium

## Research Direction

EviRoute is best understood as an **architectural prototype** and **research scaffold** for long-context reasoning. The current implementation emphasizes:

- interpretability of routing and aggregation
- modular decomposition of agent responsibilities
- inspectable state transitions
- a foundation for future upgrades such as richer entity schemas, stronger conflict detection, calibrated evaluation, and more formal equilibrium solvers

## Author

**Krish Shah**
**Lakshita Roat**
**Avighna Tripathi**

## Citation

If you build on this project in academic or experimental work, please cite the repository and clearly describe any modifications to the routing, truth-discovery, or executive aggregation layers.
