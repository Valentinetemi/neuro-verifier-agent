"""Verification tools for computational neuroscience claims."""

from __future__ import annotations

import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import requests
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

VALID_VERDICTS = {"verified", "refuted", "needs_revision"}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "run_python_simulation",
        "description": (
            "Run a short Python numerical simulation using numpy and scipy in an isolated "
            "subprocess with a strict timeout. Print key metrics to stdout."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Self contained Python 3 script using numpy or scipy that prints numeric results.",
                },
                "description": {
                    "type": "string",
                    "description": "Short description of what this simulation checks.",
                },
            },
            "required": ["code", "description"],
        },
    },
    {
        "name": "check_symbolic_math",
        "description": (
            "Check algebraic or calculus equivalence between two mathematical expressions "
            "using SymPy."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "First mathematical expression in Python or SymPy syntax.",
                },
                "expected": {
                    "type": "string",
                    "description": "Second expression to compare against.",
                },
                "variables": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of symbol names appearing in the expressions.",
                },
            },
            "required": ["expression", "expected", "variables"],
        },
    },
    {
        "name": "search_literature",
        "description": (
            "Query the live OpenAlex API for peer reviewed neuroscience papers matching a query. "
            "Returns real titles, authors, years, DOIs, URLs, and citation counts."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Concise scholarly search query.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of papers to return (1 to 5).",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "record_verdict",
        "description": (
            "Record the final grounded verification verdict after running numerical, symbolic, "
            "or literature checks."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "verdict": {
                    "type": "string",
                    "enum": ["verified", "refuted", "needs_revision"],
                    "description": "Final verdict classification.",
                },
                "summary": {
                    "type": "string",
                    "description": "Clear technical summary grounded in the tool outputs.",
                },
                "key_numbers": {
                    "type": "object",
                    "description": "Dictionary of key measured numbers from simulations or algebra.",
                },
                "citations": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of real paper citations returned by search_literature.",
                },
            },
            "required": ["verdict", "summary", "key_numbers", "citations"],
        },
    },
]

TOOL_DESCRIPTION_MAP = {t["name"]: t["description"] for t in TOOL_DEFINITIONS}


def _safe_subprocess_env() -> dict[str, str]:
    blocked_tokens = ("KEY", "SECRET", "TOKEN", "DSN", "PASSWORD", "CREDENTIAL")
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        upper = k.upper()
        if any(tok in upper for tok in blocked_tokens):
            continue
        env[k] = v
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    return env


def run_python_simulation(
    code: str,
    description: str,
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    """Execute a Python simulation script in an isolated subprocess."""
    if not code or not code.strip():
        return {
            "ok": False,
            "description": description,
            "exit_code": -1,
            "stdout": "",
            "stderr": "Empty code string supplied.",
            "runtime_ms": 0.0,
            "error_type": "SimulationInputError",
        }

    start_ts = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="neuro_sim_") as tmpdir:
        script_path = Path(tmpdir) / "simulation.py"
        script_path.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                env=_safe_subprocess_env(),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            runtime_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)
            stdout = proc.stdout[:4000]
            stderr = proc.stderr[:4000]
            if proc.returncode == 0:
                return {
                    "ok": True,
                    "description": description,
                    "exit_code": 0,
                    "stdout": stdout,
                    "stderr": stderr,
                    "runtime_ms": runtime_ms,
                }
            error_type = "SimulationRuntimeError"
            if "SyntaxError" in stderr:
                error_type = "SimulationSyntaxError"
            elif "ModuleNotFoundError" in stderr or "ImportError" in stderr:
                error_type = "SimulationImportError"
            return {
                "ok": False,
                "description": description,
                "exit_code": proc.returncode,
                "stdout": stdout,
                "stderr": stderr,
                "runtime_ms": runtime_ms,
                "error_type": error_type,
            }
        except subprocess.TimeoutExpired as exc:
            runtime_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)
            out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return {
                "ok": False,
                "description": description,
                "exit_code": -1,
                "stdout": out[:2000],
                "stderr": (err[:2000] + f"\nTimed out after {timeout_sec}s").strip(),
                "runtime_ms": runtime_ms,
                "error_type": "SimulationTimeoutError",
            }


def check_symbolic_math(
    expression: str,
    expected: str,
    variables: list[str] | None = None,
) -> dict[str, Any]:
    """Compare two mathematical expressions symbolically and numerically with SymPy."""
    transformations = standard_transformations + (
        implicit_multiplication_application,
        convert_xor,
    )
    local_dict: dict[str, Any] = {
        "ln": sp.log,
        "log": sp.log,
        "exp": sp.exp,
        "sqrt": sp.sqrt,
        "pi": sp.pi,
        "E": sp.E,
    }
    for var_name in variables or []:
        clean_name = var_name.strip()
        if clean_name:
            local_dict[clean_name] = sp.Symbol(clean_name, positive=True, real=True)

    try:
        expr_sym = parse_expr(expression, local_dict=local_dict, transformations=transformations)
        exp_sym = parse_expr(expected, local_dict=local_dict, transformations=transformations)
    except Exception as exc:
        return {
            "ok": False,
            "equivalent": False,
            "error_type": "SympyParseError",
            "error": f"Failed to parse expression: {exc}",
        }

    try:
        diff = sp.simplify(expr_sym - exp_sym)
        equivalent = bool(diff == 0)
        method = "symbolic_simplify"

        if not equivalent:
            expanded_diff = sp.simplify(sp.expand(expr_sym) - sp.expand(exp_sym))
            if expanded_diff == 0:
                equivalent = True
                diff = expanded_diff
                method = "symbolic_expand"

        # Numerical spot check when symbolic simplification leaves an opaque residual
        if not equivalent:
            free_syms = sorted(expr_sym.free_symbols | exp_sym.free_symbols, key=lambda s: s.name)
            if free_syms:
                rng = random.Random(42)
                matches = 0
                trials = 0
                for _ in range(6):
                    subs = {sym: rng.uniform(1.5, 4.5) for sym in free_syms}
                    try:
                        v1 = complex(expr_sym.evalf(subs=subs))
                        v2 = complex(exp_sym.evalf(subs=subs))
                        if abs(v1 - v2) <= 1e-6 * max(1.0, abs(v1), abs(v2)):
                            matches += 1
                        trials += 1
                    except Exception:
                        continue
                if trials >= 3 and matches == trials:
                    equivalent = True
                    method = "numerical_spot_check"

        return {
            "ok": True,
            "equivalent": equivalent,
            "method": method,
            "simplified_expression": str(sp.simplify(expr_sym)),
            "simplified_expected": str(sp.simplify(exp_sym)),
            "difference": str(diff),
        }
    except Exception as exc:
        return {
            "ok": False,
            "equivalent": False,
            "error_type": "SympyEvaluationError",
            "error": f"Symbolic check failed: {exc}",
        }


def _search_crossref(query: str, clamped: int, timeout_sec: float) -> list[dict[str, Any]]:
    url = "https://api.crossref.org/works"
    params = {"query": query.strip(), "rows": clamped}
    headers = {"User-Agent": "neuro-verifier-agent/0.1 (computational neuroscience verifier)"}
    resp = requests.get(url, params=params, headers=headers, timeout=timeout_sec)
    resp.raise_for_status()
    items = resp.json().get("message", {}).get("items", [])
    papers: list[dict[str, Any]] = []
    for item in items[:clamped]:
        titles = item.get("title") or []
        title = titles[0] if titles else "Untitled"
        authors = []
        for a in (item.get("author") or [])[:4]:
            full = " ".join(part for part in [a.get("given", ""), a.get("family", "")] if part).strip()
            if full:
                authors.append(full)
        issued = (item.get("issued") or {}).get("date-parts") or [[]]
        year = issued[0][0] if issued and issued[0] else None
        doi_raw = item.get("DOI")
        doi = f"https://doi.org/{doi_raw}" if doi_raw else None
        containers = item.get("container-title") or []
        papers.append(
            {
                "title": title,
                "authors": authors,
                "year": year,
                "doi": doi,
                "url": item.get("URL") or doi,
                "cited_by_count": item.get("is-referenced-by-count", 0),
                "venue": containers[0] if containers else None,
            }
        )
    return papers


def search_literature(
    query: str,
    max_results: int = 3,
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    """Query OpenAlex for real neuroscience literature with backoff and Crossref fallback."""
    if not query or not query.strip():
        return {
            "ok": False,
            "papers": [],
            "error_type": "LiteratureInputError",
            "error": "Query must be non empty.",
        }

    clamped = max(1, min(int(max_results), 5))
    url = "https://api.openalex.org/works"
    params = {
        "search": query.strip(),
        "per-page": clamped,
        "select": "id,doi,display_name,publication_year,cited_by_count,authorships,primary_location",
    }
    headers = {"User-Agent": "neuro-verifier-agent/0.1 (computational neuroscience verifier)"}

    payload: dict[str, Any] | None = None
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout_sec)
            if resp.status_code == 429 and attempt == 0:
                time.sleep(0.6)
                continue
            resp.raise_for_status()
            payload = resp.json()
            break
        except Exception as exc:
            last_exc = exc
            break

    if payload is None:
        # Fall back to Crossref when OpenAlex throttles anonymous requests
        try:
            fallback_papers = _search_crossref(query, clamped, timeout_sec)
            return {
                "ok": True,
                "query": query,
                "source": "crossref_fallback",
                "count": len(fallback_papers),
                "papers": fallback_papers,
            }
        except Exception:
            return {
                "ok": False,
                "query": query,
                "papers": [],
                "error_type": "LiteratureLookupError",
                "error": f"OpenAlex request failed: {last_exc}",
            }

    papers: list[dict[str, Any]] = []
    for work in payload.get("results", [])[:clamped]:
        authors = [
            a.get("author", {}).get("display_name", "")
            for a in work.get("authorships", [])[:4]
            if a.get("author", {}).get("display_name")
        ]
        doi = work.get("doi")
        primary_loc = work.get("primary_location") or {}
        source = primary_loc.get("source") or {}
        landing_url = primary_loc.get("landing_page_url") or doi or work.get("id")
        papers.append(
            {
                "title": work.get("display_name", "Untitled"),
                "authors": authors,
                "year": work.get("publication_year"),
                "doi": doi,
                "url": landing_url,
                "cited_by_count": work.get("cited_by_count", 0),
                "venue": source.get("display_name"),
            }
        )

    return {
        "ok": True,
        "query": query,
        "source": "openalex",
        "count": len(papers),
        "papers": papers,
    }


def _format_citation(entry: Any) -> str:
    if isinstance(entry, dict):
        authors = entry.get("authors") or []
        author_str = ", ".join(str(a) for a in authors[:3]) if isinstance(authors, list) else str(authors)
        year = entry.get("year")
        title = entry.get("title") or ""
        doi = entry.get("doi") or entry.get("url") or ""
        parts = [p for p in [author_str, f"({year})" if year else "", title, doi] if p]
        return " ".join(parts).strip()
    return str(entry).strip()


def record_verdict(
    verdict: str,
    summary: str,
    key_numbers: dict[str, Any] | None = None,
    citations: list[Any] | None = None,
) -> dict[str, Any]:
    """Validate and structure the final verification verdict."""
    normalized = (verdict or "").strip().lower()
    if normalized not in VALID_VERDICTS:
        return {
            "ok": False,
            "error_type": "VerdictValidationError",
            "error": f"Verdict must be one of {sorted(VALID_VERDICTS)}, got {verdict!r}.",
        }
    formatted_citations = [c for c in (_format_citation(item) for item in (citations or [])) if c]
    return {
        "ok": True,
        "verdict": normalized,
        "summary": (summary or "").strip(),
        "key_numbers": key_numbers or {},
        "citations": formatted_citations,
    }


def dispatch_tool(
    name: str,
    arguments: dict[str, Any],
    simulation_timeout_sec: float = 10.0,
) -> dict[str, Any]:
    """Dispatch a tool call by name."""
    if name == "run_python_simulation":
        return run_python_simulation(
            code=str(arguments.get("code", "")),
            description=str(arguments.get("description", "Numerical simulation")),
            timeout_sec=simulation_timeout_sec,
        )
    if name == "check_symbolic_math":
        raw_vars = arguments.get("variables") or []
        if isinstance(raw_vars, str):
            raw_vars = [v.strip() for v in raw_vars.split(",") if v.strip()]
        return check_symbolic_math(
            expression=str(arguments.get("expression", "")),
            expected=str(arguments.get("expected", "")),
            variables=[str(v) for v in raw_vars],
        )
    if name == "search_literature":
        return search_literature(
            query=str(arguments.get("query", "")),
            max_results=int(arguments.get("max_results", 3)),
        )
    if name == "record_verdict":
        return record_verdict(
            verdict=str(arguments.get("verdict", "")),
            summary=str(arguments.get("summary", "")),
            key_numbers=arguments.get("key_numbers") if isinstance(arguments.get("key_numbers"), dict) else {},
            citations=arguments.get("citations") if isinstance(arguments.get("citations"), list) else [],
        )
    return {
        "ok": False,
        "error_type": "UnknownToolError",
        "error": f"Unknown tool: {name}",
    }
