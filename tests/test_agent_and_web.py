"""Unit tests for the agent loop and FastAPI web endpoints."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from neuro_verifier.agent import NeuroVerifierAgent
from neuro_verifier.config import Settings
from neuro_verifier.web import app


def _make_fc_response(name: str, args: dict, in_tok: int = 100, out_tok: int = 30):
    part = SimpleNamespace(
        text=None,
        thought=False,
        function_call=SimpleNamespace(id=f"id_{name}", name=name, args=args),
    )
    cand = SimpleNamespace(
        content=SimpleNamespace(role="model", parts=[part]),
        finish_reason="STOP",
    )
    usage = SimpleNamespace(
        prompt_token_count=in_tok,
        candidates_token_count=out_tok,
        thoughts_token_count=0,
    )
    return SimpleNamespace(
        candidates=[cand],
        usage_metadata=usage,
        model_version="gemini-3.5-flash-lite",
    )


class _FakeGeminiClient:
    def __init__(self, responses: list):
        self._responses = list(responses)
        self.models = SimpleNamespace(generate_content=self._generate_content)

    def _generate_content(self, **kwargs):
        return self._responses.pop(0)


def test_agent_loop_executes_tools_and_records_verdict(tmp_path: Path) -> None:
    fake_client = _FakeGeminiClient(
        [
            _make_fc_response(
                "check_symbolic_math",
                {"expression": "0.138 * N", "expected": "0.138 * N", "variables": ["N"]},
            ),
            _make_fc_response(
                "record_verdict",
                {
                    "verdict": "verified",
                    "summary": "Algebraic identity confirmed.",
                    "key_numbers": {"alpha_c": 0.138},
                    "citations": ["Hopfield (1982)"],
                },
            ),
        ]
    )
    settings = Settings(
        gemini_api_key="test",
        gemini_model="gemini-3.5-flash-lite",
        sentry_dsn="",
        sentry_environment="test",
        sentry_traces_sample_rate=1.0,
        trace_log_path=tmp_path / "traces.jsonl",
        simulation_timeout_sec=5.0,
        max_agent_steps=6,
    )
    agent = NeuroVerifierAgent(settings=settings, client=fake_client)
    res = agent.verify("Hopfield capacity is 0.138 N", session_id="s-unit-1", mode="optimized")

    assert res.verdict == "verified"
    assert res.trace.model_calls == 2
    assert res.trace.tool_calls == 2
    assert res.trace.tool_failures == 0
    assert res.trace.input_tokens == 200
    assert res.trace.output_tokens == 60


def test_web_endpoints_health_claims_and_verify(tmp_path: Path) -> None:
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "NeuroVerifier Agent" in r_home.text

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_claims = client.get("/api/claims")
    assert r_claims.status_code == 200
    assert len(r_claims.json()["claims"]) == 5

    fake_gemini = _FakeGeminiClient(
        [
            _make_fc_response(
                "record_verdict",
                {
                    "verdict": "refuted",
                    "summary": "Capacity is 0.138 N, not 0.5 N.",
                    "key_numbers": {"claimed": 0.5, "actual": 0.138},
                    "citations": [],
                },
            )
        ]
    )
    settings = Settings(
        gemini_api_key="test",
        gemini_model="gemini-3.5-flash-lite",
        sentry_dsn="",
        sentry_environment="test",
        sentry_traces_sample_rate=1.0,
        trace_log_path=tmp_path / "web_traces.jsonl",
        simulation_timeout_sec=5.0,
        max_agent_steps=6,
    )
    mock_agent = NeuroVerifierAgent(settings=settings, client=fake_gemini)
    with patch("neuro_verifier.web._get_agent", return_value=mock_agent):
        r_ver = client.post("/api/verify", json={"claim": "Hopfield stores 0.5 N patterns", "mode": "optimized"})
    assert r_ver.status_code == 200
    body = r_ver.json()
    assert body["verdict"] == "refuted"
    assert body["metrics"]["tool_calls"] == 1
