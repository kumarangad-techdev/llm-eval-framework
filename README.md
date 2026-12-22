# EvalOps

EvalOps is a reusable evaluation framework for RAG applications, tool-calling agents,
multi-agent pipelines, and prompts. It combines deterministic metrics, local embeddings,
LLM-judge metrics, statistical comparisons, SQLite storage, and a regression gate.

## Architecture

```mermaid
flowchart LR
  C[CLI / Experiment YAML] --> D[Dataset]
  D --> R[Concurrent Runner]
  R --> T[Target Adapter]
  T --> M[Metrics]
  M --> S[SQLite]
  S --> G[Regression Gate]
  G --> Q[Markdown / Dashboard]
```

Targets are adapters: Python callables, HTTP endpoints, or a Gemini prompt target. EvalOps
does not import target project internals.

## Quickstart

Python 3.11 is required.

```powershell
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
# Set GEMINI_API_KEY and GEMINI_MODEL in .env.
python -m pytest
evalops run experiments/demo.yaml
```

The demo dataset and target are under `examples/`. Live Gemini calls are not used by unit
tests. Live-model parameters and OpenAI-compatible SDK behavior should be verified against
current Gemini documentation for the selected model.

## Metrics

- Exact/contains/regex matching: direct equality or pattern checks.
- JSON-schema validity: JSON parsing plus JSON Schema validation.
- Tool selection/arguments: expected versus observed tool names and arguments.
- Citation, latency, cost, and refusal behavior: presence and threshold checks.
- Embedding similarity: cosine similarity over normalized local embeddings.
- Retrieval: hit-rate@k, MRR, context precision, and context recall.
- Judge: faithfulness, relevancy, correctness and other rubric prompts.

## Statistics and gating

Bootstrap confidence intervals resample observed case scores. Baseline and candidate runs
should be paired on case identity. Repeated runs expose run-to-run variance. A gate refuses
to decide below `MIN_CASES_FOR_GATE` and requires both the configured drop threshold and
paired/noise evidence for a reliable implementation gate.

## Safety

Use dummy/public data. Target and retrieved content is untrusted data in judge prompts.
Synthetic candidates remain pending until manual review. Secrets and PII must not be logged
or stored. API calls require timeouts and retries; cache keys include model, prompt and
parameters.

## Limitations

Judge calibration, baseline storage, full HTTP integration, and live project comparisons
require real labelled/running systems. The provided datasets are intentionally small dummy
examples, so no quality numbers are claimed.
