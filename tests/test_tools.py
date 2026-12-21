"""Unit tests for computational neuroscience verification tools."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import requests

from neuro_verifier.tools import (
    check_symbolic_math,
    record_verdict,
    run_python_simulation,
    search_literature,
)


def test_simulation_runs_numpy_and_hides_secrets(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "dummy_secret_value")
    code = (
        "import os, numpy as np\n"
        "print('mean=', float(np.mean([1, 2, 3])))\n"
        "print('has_key=', 'GEMINI_API_KEY' in os.environ)\n"
    )
    res = run_python_simulation(code=code, description="Basic numpy and env isolation check")
    assert res["ok"] is True
    assert res["exit_code"] == 0
    assert "mean= 2.0" in res["stdout"]
    assert "has_key= False" in res["stdout"]


def test_simulation_syntax_and_runtime_errors() -> None:
    syn = run_python_simulation(code="def broken(:", description="Syntax error test")
    assert syn["ok"] is False
    assert syn["error_type"] == "SimulationSyntaxError"

    rt = run_python_simulation(code="1 / 0", description="Zero division test")
    assert rt["ok"] is False
    assert rt["error_type"] == "SimulationRuntimeError"


def test_simulation_timeout() -> None:
    res = run_python_simulation(
        code="import time\ntime.sleep(3)",
        description="Timeout test",
        timeout_sec=0.3,
    )
    assert res["ok"] is False
    assert res["error_type"] == "SimulationTimeoutError"


def test_check_symbolic_math_equivalent_and_mismatch() -> None:
    ok_res = check_symbolic_math(
        expression="1 / (t_ref + tau_m * ln((R * I) / (R * I - V_th)))",
        expected="1 / (t_ref - tau_m * ln(1 - V_th / (R * I)))",
        variables=["t_ref", "tau_m", "R", "I", "V_th"],
    )
    assert ok_res["ok"] is True
    assert ok_res["equivalent"] is True

    bad_res = check_symbolic_math(
        expression="0.138 * N",
        expected="0.5 * N",
        variables=["N"],
    )
    assert bad_res["ok"] is True
    assert bad_res["equivalent"] is False


def test_check_symbolic_math_parse_error() -> None:
    res = check_symbolic_math(expression="((1 + ", expected="1", variables=[])
    assert res["ok"] is False
    assert res["error_type"] == "SympyParseError"


def test_search_literature_success_and_error() -> None:
    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.return_value = {
        "results": [
            {
                "id": "https://openalex.org/W1",
                "doi": "https://doi.org/10.1073/pnas.79.8.2554",
                "display_name": "Neural networks and physical systems with emergent collective computational abilities",
                "publication_year": 1982,
                "cited_by_count": 25000,
                "authorships": [{"author": {"display_name": "J. J. Hopfield"}}],
                "primary_location": {"source": {"display_name": "PNAS"}},
            }
        ]
    }
    with patch("neuro_verifier.tools.requests.get", return_value=fake_resp):
        res = search_literature("Hopfield network storage capacity", max_results=2)
    assert res["ok"] is True
    assert res["count"] == 1
    assert res["papers"][0]["year"] == 1982

    with patch("neuro_verifier.tools.requests.get", side_effect=requests.Timeout("timed out")):
        err = search_literature("Hopfield network", max_results=2)
    assert err["ok"] is False
    assert err["error_type"] == "LiteratureLookupError"


def test_record_verdict_validation() -> None:
    good = record_verdict("verified", "Confirmed numerically.", {"alpha_c": 0.138}, ["Hopfield 1982"])
    assert good["ok"] is True
    assert good["verdict"] == "verified"

    bad = record_verdict("maybe", "Unsure", {}, [])
    assert bad["ok"] is False
    assert bad["error_type"] == "VerdictValidationError"
