"""Unit tests for Sentry v3 tracing helpers and local JSONL export."""

from __future__ import annotations

import json
from pathlib import Path

from neuro_verifier.config import Settings
from neuro_verifier.tracing import AgentTracer, init_sentry


def test_init_sentry_noop_without_dsn(tmp_path: Path) -> None:
    settings = Settings(
        gemini_api_key="",
        gemini_model="gemini-3.5-flash-lite",
        sentry_dsn="",
        sentry_environment="test",
        sentry_traces_sample_rate=1.0,
        trace_log_path=tmp_path / "traces.jsonl",
        simulation_timeout_sec=5.0,
        max_agent_steps=6,
    )
    assert init_sentry(settings) is False


def test_agent_tracer_records_spans_and_errors(tmp_path: Path) -> None:
    trace_file = tmp_path / "local_traces.jsonl"
    tracer = AgentTracer(
        session_id="sess-test-1",
        claim="Hopfield capacity is 0.138 N",
        mode="optimized",
        model="gemini-3.5-flash-lite",
        trace_log_path=trace_file,
    )

    with tracer.invoke_agent(
        system_instructions="Verify claims.",
        tool_definitions=[{"name": "run_python_simulation", "description": "Run python"}],
        input_messages=[{"role": "user", "parts": [{"type": "text", "content": "test"}]}],
    ):
        with tracer.chat(
            model="gemini-3.5-flash-lite",
            system_instructions="Verify claims.",
            tool_definitions=[],
            input_messages=[],
        ) as (span, record):
            tracer.record_chat_response(
                span=span,
                record=record,
                response_model="gemini-3.5-flash-lite",
                output_messages=[{"role": "assistant", "parts": [{"type": "text", "content": "ok"}]}],
                finish_reasons=["STOP"],
                input_tokens=120,
                output_tokens=45,
                reasoning_tokens=10,
            )

        with tracer.execute_tool(
            tool_name="run_python_simulation",
            tool_description="Run python",
            tool_arguments={"code": "1/0"},
        ) as (t_span, t_rec):
            tracer.record_tool_result(
                t_span,
                t_rec,
                {"ok": False, "error_type": "SimulationRuntimeError", "stderr": "ZeroDivisionError"},
            )

    lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["session_id"] == "sess-test-1"
    assert payload["input_tokens"] == 120
    assert payload["output_tokens"] == 45
    assert payload["reasoning_tokens"] == 10
    assert payload["tool_calls"] == 1
    assert payload["tool_failures"] == 1
    ops = [s["op"] for s in payload["spans"]]
    assert ops == ["gen_ai.invoke_agent", "gen_ai.chat", "gen_ai.execute_tool"]
    assert payload["spans"][2]["status"] == "error"
    assert payload["spans"][2]["error_type"] == "SimulationRuntimeError"
