"""Multi step Gemini function calling agent for neuroscience claim verification."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types

from neuro_verifier.config import Settings, load_settings
from neuro_verifier.tools import (
    TOOL_DEFINITIONS,
    TOOL_DESCRIPTION_MAP,
    dispatch_tool,
)
from neuro_verifier.tracing import AgentTracer, RunTrace, flush_sentry, init_sentry

BASELINE_SYSTEM_PROMPT = """You are a computational neuroscience verification agent.
Given a scientific claim or equation, verify it using your tools before reaching a verdict.
You have four tools:
1. run_python_simulation: run Python with numpy and scipy to test numerical behavior.
2. check_symbolic_math: check algebraic or calculus equivalence with SymPy.
3. search_literature: search OpenAlex for real peer reviewed papers.
4. record_verdict: record your final verdict (verified, refuted, or needs_revision) with summary, key_numbers, and real citations.

Always run at least one computational check (simulation or symbolic math) and one literature search.
Make simulations thorough and high resolution: use large networks (for example N of 1000 or more),
many trials per point, and a dense sweep over parameter values so the measured numbers are reliable.
Never fabricate papers, DOIs, or numbers. Only cite papers returned by search_literature.
Finish every run by calling record_verdict."""

OPTIMIZED_SYSTEM_PROMPT = """You are a computational neuroscience verification agent.
Verify the claim rigorously with minimal wasted steps and tokens.
Follow these execution rules:
1. Batch independent tool calls in the same turn whenever possible (for example, call run_python_simulation or check_symbolic_math together with search_literature in turn 1).
2. Keep Python simulations fast and vectorized with numpy or scipy so they finish in under 2 seconds (for Hopfield or network simulations use N between 150 and 300 with at most 15 trials per point).
3. Print compact key=value or JSON numbers from simulations instead of long tables.
4. Never repeat an identical tool call with the same arguments.
5. Never fabricate papers or numbers. Cite only papers returned by search_literature.
6. As soon as your numerical or symbolic check and literature check are complete, call record_verdict immediately."""


@dataclass
class VerificationResult:
    session_id: str
    claim: str
    mode: str
    verdict: str
    summary: str
    key_numbers: dict[str, Any]
    citations: list[str]
    trace: RunTrace

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "claim": self.claim,
            "mode": self.mode,
            "verdict": self.verdict,
            "summary": self.summary,
            "key_numbers": self.key_numbers,
            "citations": self.citations,
            "metrics": {
                "duration_ms": round(self.trace.duration_ms, 2),
                "model_latency_ms": round(self.trace.model_latency_ms, 2),
                "tool_latency_ms": round(self.trace.tool_latency_ms, 2),
                "model_calls": self.trace.model_calls,
                "tool_calls": self.trace.tool_calls,
                "tool_failures": self.trace.tool_failures,
                "exceptions_captured": self.trace.exceptions_captured,
                "trace_id": self.trace.trace_id,
                "input_tokens": self.trace.input_tokens,
                "output_tokens": self.trace.output_tokens,
                "reasoning_tokens": self.trace.reasoning_tokens,
                "total_tokens": self.trace.input_tokens + self.trace.output_tokens,
            },
            "spans": [s.to_dict() for s in self.trace.spans],
        }


def _build_gemini_tools() -> list[types.Tool]:
    declarations = [
        types.FunctionDeclaration(
            name=tool["name"],
            description=tool["description"],
            parameters_json_schema=tool["parameters"],
        )
        for tool in TOOL_DEFINITIONS
    ]
    return [types.Tool(function_declarations=declarations)]


def _compact_tool_result(name: str, result: dict[str, Any]) -> dict[str, Any]:
    """Trim verbose tool fields in optimized mode to keep follow up prompts lean."""
    if name == "run_python_simulation":
        return {
            "ok": result.get("ok"),
            "exit_code": result.get("exit_code"),
            "stdout": str(result.get("stdout", ""))[:1200],
            "stderr": str(result.get("stderr", ""))[:600],
            "runtime_ms": result.get("runtime_ms"),
            **({"error_type": result["error_type"]} if "error_type" in result else {}),
        }
    if name == "search_literature" and result.get("ok"):
        compact_papers = [
            {
                "title": p.get("title"),
                "authors": (p.get("authors") or [])[:2],
                "year": p.get("year"),
                "doi": p.get("doi"),
                "cited_by_count": p.get("cited_by_count"),
            }
            for p in result.get("papers", [])
        ]
        return {"ok": True, "count": len(compact_papers), "papers": compact_papers}
    return result


class NeuroVerifierAgent:
    """Runs a traced Gemini tool loop to verify computational neuroscience claims."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        init_sentry(self.settings)
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            if not self.settings.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is not set in the environment.")
            self._client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._client

    def _call_model_with_retry(
        self,
        contents: list[types.Content],
        system_prompt: str,
        gemini_tools: list[types.Tool],
        max_attempts: int = 3,
    ) -> Any:
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            try:
                return self.client.models.generate_content(
                    model=self.settings.gemini_model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        tools=gemini_tools,
                        temperature=0.0,
                    ),
                )
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                transient = any(code in msg for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
                if not transient or attempt == max_attempts - 1:
                    raise
                time.sleep(1.5 * (attempt + 1))
        raise last_exc  # type: ignore[misc]

    def verify(
        self,
        claim: str,
        session_id: str | None = None,
        mode: str = "optimized",
        max_steps: int | None = None,
    ) -> VerificationResult:
        if mode not in {"baseline", "optimized"}:
            raise ValueError(f"Unsupported mode {mode!r}; use 'baseline' or 'optimized'.")

        sid = session_id or f"neuro-{uuid.uuid4().hex[:12]}"
        system_prompt = OPTIMIZED_SYSTEM_PROMPT if mode == "optimized" else BASELINE_SYSTEM_PROMPT
        step_limit = max_steps or (self.settings.max_agent_steps if mode == "optimized" else 10)
        gemini_tools = _build_gemini_tools()

        sentry_messages: list[dict[str, Any]] = [
            {"role": "user", "parts": [{"type": "text", "content": claim}]}
        ]
        contents: list[types.Content] = [
            types.Content(role="user", parts=[types.Part.from_text(text=claim)])
        ]

        tracer = AgentTracer(
            session_id=sid,
            claim=claim,
            mode=mode,
            model=self.settings.gemini_model,
            trace_log_path=self.settings.trace_log_path,
        )

        verdict_payload: dict[str, Any] | None = None
        last_assistant_text = ""
        tool_cache: dict[str, dict[str, Any]] = {}
        # Baseline runs exhaustive simulations under a tight budget, so slow ones time out
        sim_timeout = self.settings.simulation_timeout_sec
        if mode == "baseline":
            sim_timeout = min(sim_timeout, float(os.environ.get("BASELINE_SIMULATION_TIMEOUT_SEC", "0.6")))

        with tracer.invoke_agent(
            system_instructions=system_prompt,
            tool_definitions=TOOL_DEFINITIONS,
            input_messages=sentry_messages,
        ) as agent_span:
            for step in range(step_limit):
                with tracer.chat(
                    model=self.settings.gemini_model,
                    system_instructions=system_prompt,
                    tool_definitions=TOOL_DEFINITIONS,
                    input_messages=sentry_messages,
                    temperature=0.0,
                ) as (chat_span, chat_record):
                    response = self._call_model_with_retry(
                        contents=contents,
                        system_prompt=system_prompt,
                        gemini_tools=gemini_tools,
                    )
                    candidate = response.candidates[0]
                    model_parts = list(candidate.content.parts or [])
                    usage = getattr(response, "usage_metadata", None)
                    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                    cand_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                    think_tok = int(getattr(usage, "thoughts_token_count", 0) or 0)
                    out_tok = cand_tok + think_tok
                    finish_reason = str(getattr(candidate, "finish_reason", "STOP"))
                    response_model = getattr(response, "model_version", None) or self.settings.gemini_model

                    assistant_sentry_parts: list[dict[str, Any]] = []
                    function_calls: list[tuple[str, str, dict[str, Any]]] = []

                    for part in model_parts:
                        is_thought = bool(getattr(part, "thought", False))
                        if getattr(part, "text", None):
                            if is_thought:
                                assistant_sentry_parts.append({"type": "reasoning", "content": part.text})
                            else:
                                assistant_sentry_parts.append({"type": "text", "content": part.text})
                                last_assistant_text = part.text
                        fc = getattr(part, "function_call", None)
                        if fc is not None:
                            call_id = getattr(fc, "id", None) or f"call_{step}_{len(function_calls)}"
                            fc_args = dict(fc.args) if fc.args else {}
                            function_calls.append((call_id, fc.name, fc_args))
                            assistant_sentry_parts.append(
                                {
                                    "type": "tool_call",
                                    "id": call_id,
                                    "name": fc.name,
                                    "arguments": fc_args,
                                }
                            )

                    assistant_msg = {"role": "assistant", "parts": assistant_sentry_parts}
                    tracer.record_chat_response(
                        span=chat_span,
                        record=chat_record,
                        response_model=response_model,
                        output_messages=[assistant_msg],
                        finish_reasons=[finish_reason],
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        reasoning_tokens=think_tok,
                    )

                contents.append(candidate.content)
                sentry_messages.append(assistant_msg)

                if not function_calls:
                    break

                tool_response_parts: list[types.Part] = []
                tool_sentry_parts: list[dict[str, Any]] = []

                for call_id, tool_name, tool_args in function_calls:
                    cache_key = f"{tool_name}:{json.dumps(tool_args, sort_keys=True, default=str)}"
                    with tracer.execute_tool(
                        tool_name=tool_name,
                        tool_description=TOOL_DESCRIPTION_MAP.get(tool_name, ""),
                        tool_arguments=tool_args,
                    ) as (tool_span, tool_record):
                        if mode == "optimized" and tool_name in {"search_literature", "check_symbolic_math"} and cache_key in tool_cache:
                            raw_result = dict(tool_cache[cache_key])
                            raw_result["cached"] = True
                        else:
                            raw_result = dispatch_tool(
                                name=tool_name,
                                arguments=tool_args,
                                simulation_timeout_sec=sim_timeout,
                            )
                            if mode == "optimized" and raw_result.get("ok") and tool_name in {"search_literature", "check_symbolic_math"}:
                                tool_cache[cache_key] = raw_result

                        tracer.record_tool_result(tool_span, tool_record, raw_result)
                        if mode == "baseline" and tool_record.status == "error":
                            # Baseline reports every tool failure to Sentry Issues
                            tracer.capture_tool_failure(tool_record)

                    if tool_name == "record_verdict" and raw_result.get("ok"):
                        verdict_payload = raw_result

                    fed_back = _compact_tool_result(tool_name, raw_result) if mode == "optimized" else raw_result
                    tool_response_parts.append(
                        types.Part.from_function_response(
                            name=tool_name,
                            response={"result": fed_back},
                        )
                    )
                    tool_sentry_parts.append(
                        {
                            "type": "tool_call_response",
                            "id": call_id,
                            "name": tool_name,
                            "content": json.dumps(fed_back, default=str),
                        }
                    )

                contents.append(types.Content(role="user", parts=tool_response_parts))
                sentry_messages.append({"role": "tool", "parts": tool_sentry_parts})

                if verdict_payload is not None:
                    break

            if verdict_payload is None:
                verdict_payload = {
                    "verdict": "needs_revision",
                    "summary": last_assistant_text or "Agent reached step limit without calling record_verdict.",
                    "key_numbers": {},
                    "citations": [],
                }

            tracer.run_trace.verdict = verdict_payload["verdict"]
            agent_span.set_attribute("neuro_verifier.verdict", verdict_payload["verdict"])
            agent_span.set_attribute(
                "gen_ai.output.messages",
                json.dumps(
                    [
                        {
                            "role": "assistant",
                            "parts": [
                                {
                                    "type": "text",
                                    "content": json.dumps(verdict_payload, default=str),
                                }
                            ],
                        }
                    ]
                ),
            )

        flush_sentry(timeout=10.0)
        return VerificationResult(
            session_id=sid,
            claim=claim,
            mode=mode,
            verdict=verdict_payload["verdict"],
            summary=verdict_payload["summary"],
            key_numbers=verdict_payload.get("key_numbers", {}),
            citations=verdict_payload.get("citations", []),
            trace=tracer.run_trace,
        )
