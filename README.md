# NeuroVerifier Agent

A computational neuroscience math and simulation verifier agent built with Gemini function calling, Python/NumPy/SciPy simulation, SymPy symbolic algebra, live OpenAlex/Crossref literature lookup, and Sentry v3 Agent Tracing.

## What It Does

Given a computational neuroscience claim or equation (such as Hopfield network storage capacity, diluted Hopfield scaling, leaky integrate-and-fire firing rates, or Hebbian learning stability), the agent:

1. Runs isolated Python simulations (`run_python_simulation`) with strict timeouts and environment secret stripping.
2. Verifies algebraic and calculus identities (`check_symbolic_math`) using SymPy.
3. Searches live scholarly APIs (`search_literature` via OpenAlex with Crossref fallback) for real papers and DOIs.
4. Produces a structured, grounded verdict (`verified`, `refuted`, or `needs_revision`) with measured numbers and real citations via `record_verdict`.

## Sentry v3 Agent Tracing

Instrumented manually following Sentry Python SDK 3.x AI Agent Monitoring conventions:

- Root `gen_ai.invoke_agent` span per verification run with `gen_ai.conversation.id` set via `scope.set_conversation_id(session_id)`.
- Child `gen_ai.chat` spans with `gen_ai.provider.name="gcp.gemini"`, `gen_ai.request.model`, `gen_ai.response.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.usage.reasoning.output_tokens`, and `{role, parts}` message payloads.
- Child `gen_ai.execute_tool` spans with `gen_ai.tool.name`, `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result`, and explicit `error.type` + `status="error"` tagging on timeouts, runtime errors, parse errors, and upstream API failures.
- Graceful no-op when `SENTRY_DSN` is unset, plus local JSONL trace export to `traces/local_traces.jsonl`.

## Setup

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
cp .env.example .env
# Set GEMINI_API_KEY and optional SENTRY_DSN in your environment
```

## Usage

Run the CLI:

```bash
.venv/bin/neuro-verifier verify "In a standard Hopfield network, critical capacity is approximately 0.138 * N."
.venv/bin/neuro-verifier traces --limit 5
```

Run the benchmark suite:

```bash
.venv/bin/python scripts/run_benchmark.py --mode compare --claims hopfield-capacity-true hopfield-capacity-false lif-firing-rate-true
```

Start the FastAPI web demo:

```bash
.venv/bin/uvicorn neuro_verifier.web:app --reload --port 8000
```

Run unit tests:

```bash
.venv/bin/pytest -v
```
