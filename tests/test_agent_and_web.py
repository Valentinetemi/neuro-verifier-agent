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


class _RecordingGeminiClient(_FakeGeminiClient):
    def __init__(self, responses: list):
        super().__init__(responses)
        self.calls: list[dict] = []

    def _generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return super()._generate_content(**kwargs)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        gemini_api_key="test",
        gemini_model="gemini-3.5-flash-lite",
        sentry_dsn="",
        sentry_environment="test",
        sentry_traces_sample_rate=1.0,
        trace_log_path=tmp_path / "traces.jsonl",
        simulation_timeout_sec=5.0,
        max_agent_steps=6,
    )


def _literature_then_verdict_client() -> _RecordingGeminiClient:
    return _RecordingGeminiClient(
        [
            _make_fc_response("search_literature", {"query": "Hopfield storage capacity"}),
            _make_fc_response(
                "record_verdict",
                {
                    "verdict": "verified",
                    "summary": "Matches the literature.",
                    "key_numbers": {"alpha_c": 0.138},
                    "citations": ["Amit (1985)"],
                },
            ),
        ]
    )


def _fed_back_literature_result(client: _RecordingGeminiClient) -> dict:
    second_call_contents = client.calls[1]["contents"]
    for content in second_call_contents:
        for part in content.parts or []:
            fr = getattr(part, "function_response", None)
            if fr is not None and fr.name == "search_literature":
                return fr.response["result"]
    raise AssertionError("No literature tool response was fed back")


FAKE_LITERATURE = {
    "ok": True,
    "source": "openalex",
    "papers": [
        {
            "title": "Storage capacity in symmetric neural networks",
            "authors": ["A", "B", "C"],
            "year": 1985,
            "doi": "10.0/example",
            "cited_by_count": 10,
            "abstract": "A long abstract that optimized mode trims away.",
        }
    ],
}


def test_baseline_prompt_is_neutral(tmp_path: Path) -> None:
    from neuro_verifier.agent import BASELINE_SYSTEM_PROMPT

    lowered = BASELINE_SYSTEM_PROMPT.lower()
    for phrase in ("1000", "many trials", "dense sweep", "batch", "parallel", "vectorized"):
        assert phrase not in lowered

    client = _literature_then_verdict_client()
    agent = NeuroVerifierAgent(settings=_settings(tmp_path), client=client)
    res = agent.verify("Hopfield capacity is 0.138 N", mode="baseline")
    assert client.calls[0]["config"].system_instruction == BASELINE_SYSTEM_PROMPT
    assert res.session_id.startswith("ablation-baseline-")
    assert res.trace.mode == "baseline"


def test_baseline_uses_normal_simulation_timeout(tmp_path: Path) -> None:
    client = _RecordingGeminiClient(
        [
            _make_fc_response(
                "run_python_simulation",
                {"code": "print('ok=1')", "description": "tiny sim"},
            ),
            _make_fc_response(
                "record_verdict",
                {"verdict": "verified", "summary": "ok", "key_numbers": {}, "citations": []},
            ),
        ]
    )
    seen: list[float] = []

    def fake_dispatch(name, arguments, simulation_timeout_sec=10.0):
        if name == "run_python_simulation":
            seen.append(simulation_timeout_sec)
            return {"ok": True, "stdout": "ok=1", "stderr": "", "exit_code": 0}
        return {"ok": True, "verdict": "verified", "summary": "ok", "key_numbers": {}, "citations": []}

    agent = NeuroVerifierAgent(settings=_settings(tmp_path), client=client)
    with patch("neuro_verifier.agent.dispatch_tool", side_effect=fake_dispatch):
        agent.verify("Hopfield capacity is 0.138 N", mode="baseline")
    assert seen == [5.0]


def test_batched_only_uses_optimized_prompt_without_compaction(tmp_path: Path) -> None:
    from neuro_verifier.agent import OPTIMIZED_SYSTEM_PROMPT

    results = {}
    for mode in ("baseline", "batched_only", "optimized"):
        client = _literature_then_verdict_client()
        agent = NeuroVerifierAgent(settings=_settings(tmp_path), client=client)
        def fake_dispatch(name, arguments, simulation_timeout_sec=10.0):
            if name == "record_verdict":
                return {"ok": True, **arguments}
            return dict(FAKE_LITERATURE)

        with patch("neuro_verifier.agent.dispatch_tool", side_effect=fake_dispatch):
            res = agent.verify("Hopfield capacity is 0.138 N", mode=mode)
        results[mode] = (client, _fed_back_literature_result(client), res)

    batched_client, batched_fed, batched_res = results["batched_only"]
    assert batched_client.calls[0]["config"].system_instruction == OPTIMIZED_SYSTEM_PROMPT
    assert batched_res.session_id.startswith("ablation-batched_only-")
    assert batched_fed["papers"][0]["abstract"]
    assert len(batched_fed["papers"][0]["authors"]) == 3

    _, optimized_fed, _ = results["optimized"]
    assert "abstract" not in optimized_fed["papers"][0]
    assert len(optimized_fed["papers"][0]["authors"]) == 2


def test_unknown_mode_is_rejected(tmp_path: Path) -> None:
    import pytest

    agent = NeuroVerifierAgent(settings=_settings(tmp_path), client=_literature_then_verdict_client())
    with pytest.raises(ValueError):
        agent.verify("Hopfield capacity is 0.138 N", mode="turbo")
