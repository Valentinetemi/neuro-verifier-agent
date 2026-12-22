"""Benchmark runner for NeuroVerifier Agent across baseline, batched_only, and optimized modes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neuro_verifier.agent import NeuroVerifierAgent
from neuro_verifier.config import load_settings


def _print_table(rows: list[dict]) -> None:
    header = (
        f"{'Claim ID':<26} {'Mode':<10} {'Verdict':<14} {'Match':<6} "
        f"{'Total(ms)':>9} {'Model(ms)':>9} {'Tools':>6} {'Errs':>5} "
        f"{'InTok':>7} {'OutTok':>7}"
    )
    print(header)
    print("=" * len(header))
    for r in rows:
        print(
            f"{r['id']:<26} {r['mode']:<10} {r['verdict']:<14} {str(r['match']):<6} "
            f"{r['duration_ms']:>9.0f} {r['model_latency_ms']:>9.0f} {r['tool_calls']:>6} {r['tool_failures']:>5} "
            f"{r['input_tokens']:>7} {r['output_tokens']:>7}"
        )


def run(mode: str, claim_ids: list[str] | None, limit: int | None) -> int:
    claims_path = ROOT / "benchmarks" / "claims.json"
    claims = json.loads(claims_path.read_text(encoding="utf-8"))
    if claim_ids:
        wanted = set(claim_ids)
        claims = [c for c in claims if c["id"] in wanted]
    if limit is not None:
        claims = claims[:limit]

    modes = ["baseline", "batched_only", "optimized"] if mode == "compare" else [mode]
    agent = NeuroVerifierAgent(settings=load_settings())
    rows: list[dict] = []

    for m in modes:
        for item in claims:
            session_id = f"ablation-{m}-{item['id']}"
            result = agent.verify(claim=item["claim"], session_id=session_id, mode=m)
            t = result.trace
            rows.append(
                {
                    "id": item["id"],
                    "mode": m,
                    "verdict": result.verdict,
                    "expected": item["expected_verdict"],
                    "match": result.verdict == item["expected_verdict"],
                    "duration_ms": t.duration_ms,
                    "model_latency_ms": t.model_latency_ms,
                    "tool_calls": t.tool_calls,
                    "tool_failures": t.tool_failures,
                    "input_tokens": t.input_tokens,
                    "output_tokens": t.output_tokens,
                }
            )

    _print_table(rows)

    if mode == "compare":
        for m in ["baseline", "batched_only", "optimized"]:
            sub = [r for r in rows if r["mode"] == m]
            if not sub:
                continue
            avg_ms = sum(r["duration_ms"] for r in sub) / len(sub)
            tot_in = sum(r["input_tokens"] for r in sub)
            tot_out = sum(r["output_tokens"] for r in sub)
            tot_err = sum(r["tool_failures"] for r in sub)
            print(
                f"Summary [{m}]: runs={len(sub)} avg_latency={avg_ms:.0f}ms "
                f"total_tokens={tot_in}in/{tot_out}out tool_failures={tot_err}"
            )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run computational neuroscience benchmark claims.")
    parser.add_argument("--mode", choices=["baseline", "batched_only", "optimized", "compare"], default="optimized")
    parser.add_argument("--claims", nargs="*", default=None, help="Specific claim IDs to run")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of claims")
    args = parser.parse_args()
    return run(mode=args.mode, claim_ids=args.claims, limit=args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
