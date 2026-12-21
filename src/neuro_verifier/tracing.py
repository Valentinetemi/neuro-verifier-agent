"""Sentry v3 Agent Tracing helpers and local JSONL trace exporter."""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import sentry_sdk

from neuro_verifier.config import Settings

AGENT_NAME = "NeuroVerifier Agent"
PIPELINE_NAME = "neuro-verifier"

_sentry_initialized = False


def init_sentry(settings: Settings) -> bool:
    """Initialize Sentry SDK when SENTRY_DSN is configured."""
    global _sentry_initialized
    if _sentry_initialized:
        return bool(settings.sentry_dsn)
    if not settings.sentry_dsn:
        return False
    sentry_sdk.init(
        dsn=settings.sentry_dsn,
        environment=settings.sentry_environment,
        traces_sample_rate=settings.sentry_traces_sample_rate,
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        debug=os.environ.get("SENTRY_DEBUG", "").lower() in {"1", "true", "yes"},
    )
    _sentry_initialized = True
    return True


def flush_sentry(timeout: float = 10.0) -> None:
    if _sentry_initialized:
        sentry_sdk.flush(timeout=timeout)


def _truncate(value: str, max_chars: int = 8000) -> str:
    if len(value) <= max_chars:
        return value
    return value[:max_chars] + "...[truncated]"


@dataclass
class SpanRecord:
    span_id: str
    op: str
    name: str
    started_at: str
    duration_ms: float = 0.0
    status: str = "ok"
    error_type: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "op": self.op,
            "name": self.name,
            "started_at": self.started_at,
            "duration_ms": round(self.duration_ms, 2),
            "status": self.status,
            "error_type": self.error_type,
            "attributes": self.attributes,
        }


@dataclass
class RunTrace:
    session_id: str
    claim: str
    mode: str
    model: str
    started_at: str
    duration_ms: float = 0.0
    verdict: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    model_latency_ms: float = 0.0
    tool_latency_ms: float = 0.0
    model_calls: int = 0
    trace_id: str | None = None
    exceptions_captured: int = 0
    tool_calls: int = 0
    tool_failures: int = 0
    spans: list[SpanRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "claim": self.claim,
            "mode": self.mode,
            "model": self.model,
            "started_at": self.started_at,
            "duration_ms": round(self.duration_ms, 2),
            "verdict": self.verdict,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
            "model_latency_ms": round(self.model_latency_ms, 2),
            "tool_latency_ms": round(self.tool_latency_ms, 2),
            "model_calls": self.model_calls,
            "trace_id": self.trace_id,
            "exceptions_captured": self.exceptions_captured,
            "tool_calls": self.tool_calls,
            "tool_failures": self.tool_failures,
            "spans": [s.to_dict() for s in self.spans],
        }


class ToolFailure(Exception):
    """Raised view of a failed tool result so Sentry records it as an issue."""


class AgentTracer:
    """Wraps Sentry v3 AI agent spans and mirrors them to a local JSONL file."""

    def __init__(
        self,
        session_id: str,
        claim: str,
        mode: str,
        model: str,
        trace_log_path: Path,
    ) -> None:
        self.trace_log_path = trace_log_path
        self.run_trace = RunTrace(
            session_id=session_id,
            claim=claim,
            mode=mode,
            model=model,
            started_at=datetime.now(timezone.utc).isoformat(),
        )

    @contextmanager
    def invoke_agent(
        self,
        system_instructions: str,
        tool_definitions: list[dict[str, Any]],
        input_messages: list[dict[str, Any]],
    ) -> Iterator[Any]:
        start_ts = time.perf_counter()
        attrs: dict[str, Any] = {
            "sentry.op": "gen_ai.invoke_agent",
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.provider.name": "gcp.gemini",
            "gen_ai.system": "gcp.gemini",
            "gen_ai.request.model": self.run_trace.model,
            "gen_ai.pipeline.name": PIPELINE_NAME,
            "gen_ai.conversation.id": self.run_trace.session_id,
            "gen_ai.system_instructions": _truncate(system_instructions, 4000),
            "gen_ai.tool.definitions": _truncate(json.dumps(tool_definitions), 6000),
            "gen_ai.input.messages": _truncate(json.dumps(input_messages), 6000),
            "neuro_verifier.mode": self.run_trace.mode,
        }
        record = SpanRecord(
            span_id=uuid.uuid4().hex[:16],
            op="gen_ai.invoke_agent",
            name=f"invoke_agent {AGENT_NAME}",
            started_at=datetime.now(timezone.utc).isoformat(),
            attributes=dict(attrs),
        )
        self.run_trace.spans.append(record)

        with sentry_sdk.isolation_scope() as scope:
            # Each verification run gets its own trace id
            sentry_sdk.traces.new_trace()
            scope.set_conversation_id(self.run_trace.session_id)
            scope.set_tag("neuro_verifier.mode", self.run_trace.mode)
            with sentry_sdk.start_span(
                name=f"invoke_agent {AGENT_NAME}",
                attributes=attrs,
            ) as span:
                self.run_trace.trace_id = getattr(span, "trace_id", None)
                try:
                    yield span
                except Exception as exc:
                    record.status = "error"
                    self.capture_agent_exception(exc)
                    record.error_type = type(exc).__name__
                    span.status = "error"
                    span.set_attribute("error.type", type(exc).__name__)
                    span.set_attribute("sentry.status.message", repr(exc))
                    record.attributes["sentry.status.message"] = _truncate(repr(exc), 1000)
                    raise
                finally:
                    elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
                    record.duration_ms = elapsed_ms
                    self.run_trace.duration_ms = elapsed_ms
                    total_tokens = self.run_trace.input_tokens + self.run_trace.output_tokens
                    span.set_attribute("gen_ai.usage.input_tokens", self.run_trace.input_tokens)
                    span.set_attribute("gen_ai.usage.output_tokens", self.run_trace.output_tokens)
                    span.set_attribute("gen_ai.usage.total_tokens", total_tokens)
                    if self.run_trace.reasoning_tokens:
                        span.set_attribute(
                            "gen_ai.usage.reasoning.output_tokens",
                            self.run_trace.reasoning_tokens,
                        )
                    record.attributes["gen_ai.usage.input_tokens"] = self.run_trace.input_tokens
                    record.attributes["gen_ai.usage.output_tokens"] = self.run_trace.output_tokens
                    record.attributes["gen_ai.usage.total_tokens"] = total_tokens
                    self.save_local_trace()

    @contextmanager
    def chat(
        self,
        model: str,
        system_instructions: str,
        tool_definitions: list[dict[str, Any]],
        input_messages: list[dict[str, Any]],
        temperature: float = 0.0,
    ) -> Iterator[tuple[Any, SpanRecord]]:
        start_ts = time.perf_counter()
        attrs: dict[str, Any] = {
            "sentry.op": "gen_ai.chat",
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": "gcp.gemini",
            "gen_ai.system": "gcp.gemini",
            "gen_ai.request.model": model,
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.pipeline.name": PIPELINE_NAME,
            "gen_ai.conversation.id": self.run_trace.session_id,
            "gen_ai.request.temperature": temperature,
            "gen_ai.system_instructions": _truncate(system_instructions, 4000),
            "gen_ai.tool.definitions": _truncate(json.dumps(tool_definitions), 6000),
            "gen_ai.input.messages": _truncate(json.dumps(input_messages), 8000),
        }
        record = SpanRecord(
            span_id=uuid.uuid4().hex[:16],
            op="gen_ai.chat",
            name=f"chat {model}",
            started_at=datetime.now(timezone.utc).isoformat(),
            attributes=dict(attrs),
        )
        self.run_trace.spans.append(record)
        self.run_trace.model_calls += 1

        with sentry_sdk.start_span(name=f"chat {model}", attributes=attrs) as span:
            try:
                yield span, record
            except Exception as exc:
                record.status = "error"
                record.error_type = type(exc).__name__
                span.status = "error"
                span.set_attribute("error.type", type(exc).__name__)
                span.set_attribute("sentry.status.message", repr(exc))
                record.attributes["sentry.status.message"] = _truncate(repr(exc), 1000)
                raise
            finally:
                elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
                record.duration_ms = elapsed_ms
                self.run_trace.model_latency_ms += elapsed_ms

    def record_chat_response(
        self,
        span: Any,
        record: SpanRecord,
        response_model: str,
        output_messages: list[dict[str, Any]],
        finish_reasons: list[str],
        input_tokens: int,
        output_tokens: int,
        reasoning_tokens: int = 0,
    ) -> None:
        total_tokens = input_tokens + output_tokens
        out_json = _truncate(json.dumps(output_messages), 8000)
        reasons_json = json.dumps(finish_reasons)

        span.set_attribute("gen_ai.response.model", response_model)
        span.set_attribute("gen_ai.output.messages", out_json)
        span.set_attribute("gen_ai.response.finish_reasons", reasons_json)
        span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
        span.set_attribute("gen_ai.usage.total_tokens", total_tokens)
        if reasoning_tokens:
            span.set_attribute("gen_ai.usage.reasoning.output_tokens", reasoning_tokens)

        record.attributes.update(
            {
                "gen_ai.response.model": response_model,
                "gen_ai.output.messages": out_json,
                "gen_ai.response.finish_reasons": reasons_json,
                "gen_ai.usage.input_tokens": input_tokens,
                "gen_ai.usage.output_tokens": output_tokens,
                "gen_ai.usage.total_tokens": total_tokens,
            }
        )
        if reasoning_tokens:
            record.attributes["gen_ai.usage.reasoning.output_tokens"] = reasoning_tokens

        self.run_trace.input_tokens += input_tokens
        self.run_trace.output_tokens += output_tokens
        self.run_trace.reasoning_tokens += reasoning_tokens

    @contextmanager
    def execute_tool(
        self,
        tool_name: str,
        tool_description: str,
        tool_arguments: dict[str, Any],
    ) -> Iterator[tuple[Any, SpanRecord]]:
        start_ts = time.perf_counter()
        args_json = _truncate(json.dumps(tool_arguments, default=str), 6000)
        attrs: dict[str, Any] = {
            "sentry.op": "gen_ai.execute_tool",
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.pipeline.name": PIPELINE_NAME,
            "gen_ai.conversation.id": self.run_trace.session_id,
            "gen_ai.tool.name": tool_name,
            "gen_ai.tool.description": tool_description,
            "gen_ai.tool.call.arguments": args_json,
        }
        record = SpanRecord(
            span_id=uuid.uuid4().hex[:16],
            op="gen_ai.execute_tool",
            name=f"execute_tool {tool_name}",
            started_at=datetime.now(timezone.utc).isoformat(),
            attributes=dict(attrs),
        )
        self.run_trace.spans.append(record)
        self.run_trace.tool_calls += 1

        with sentry_sdk.start_span(name=f"execute_tool {tool_name}", attributes=attrs) as span:
            try:
                yield span, record
            except Exception as exc:
                self.mark_tool_error(span, record, type(exc).__name__, repr(exc))
                raise
            finally:
                elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
                record.duration_ms = elapsed_ms
                self.run_trace.tool_latency_ms += elapsed_ms

    def record_tool_result(
        self,
        span: Any,
        record: SpanRecord,
        result: dict[str, Any],
    ) -> None:
        result_json = _truncate(json.dumps(result, default=str), 6000)
        span.set_attribute("gen_ai.tool.call.result", result_json)
        record.attributes["gen_ai.tool.call.result"] = result_json
        if not result.get("ok", True):
            error_type = str(result.get("error_type") or "ToolExecutionError")
            error_message = str(result.get("error") or result.get("stderr") or "Tool returned error")
            self.mark_tool_error(span, record, error_type, error_message)

    def capture_agent_exception(self, exc: BaseException) -> str | None:
        """Send an exception to Sentry while the agent span is active so it links to the trace."""
        self.run_trace.exceptions_captured += 1
        if not _sentry_initialized:
            return None
        return sentry_sdk.capture_exception(exc)

    def capture_tool_failure(self, record: SpanRecord) -> str | None:
        error_type = record.error_type or "ToolExecutionError"
        message = str(record.attributes.get("sentry.status.message") or "Tool returned error")
        failure = ToolFailure(f"{record.name} failed with {error_type}: {message}")
        return self.capture_agent_exception(failure)

    def mark_tool_error(
        self,
        span: Any,
        record: SpanRecord,
        error_type: str,
        error_message: str,
    ) -> None:
        if record.status != "error":
            self.run_trace.tool_failures += 1
        record.status = "error"
        record.error_type = error_type
        span.status = "error"
        span.set_attribute("error.type", error_type)
        span.set_attribute("sentry.status.message", _truncate(error_message, 1000))
        record.attributes["error.type"] = error_type
        record.attributes["sentry.status.message"] = _truncate(error_message, 1000)

    def save_local_trace(self) -> None:
        self.trace_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(self.run_trace.to_dict(), default=str) + "\n")
