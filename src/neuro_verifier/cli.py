"""Command line interface for the neuroscience verifier agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from neuro_verifier.agent import NeuroVerifierAgent
from neuro_verifier.config import load_settings
from neuro_verifier.tracing import flush_sentry


def _print_result(data: dict) -> None:
    metrics = data["metrics"]
    print(f"Session:   {data['session_id']}")
    print(f"Mode:      {data['mode']}")
    print(f"Verdict:   {data['verdict'].upper()}")
    print(f"Summary:   {data['summary']}")
    if data["key_numbers"]:
        print(f"Numbers:   {json.dumps(data['key_numbers'])}")
    if data["citations"]:
        print("Citations:")
        for cite in data["citations"]:
            print(f"  * {cite}")
    print(
        f"Metrics:   total={metrics['duration_ms']:.0f}ms "
        f"model={metrics['model_latency_ms']:.0f}ms "
        f"tools={metrics['tool_latency_ms']:.0f}ms "
        f"calls={metrics['model_calls']}m/{metrics['tool_calls']}t "
        f"tool_failures={metrics['tool_failures']} "
        f"tokens={metrics['input_tokens']}in/{metrics['output_tokens']}out"
    )


def _show_traces(trace_path: Path, limit: int) -> None:
    if not trace_path.exists():
        print(f"No traces found at {trace_path}")
        return
    lines = [ln for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for raw in lines[-limit:]:
        entry = json.loads(raw)
        print(
            f"{entry['started_at']} | {entry['session_id']} | {entry['mode']} | "
            f"verdict={entry['verdict']} | {entry['duration_ms']:.0f}ms | "
            f"tokens={entry['input_tokens']}in/{entry['output_tokens']}out | "
            f"tools={entry['tool_calls']} (err={entry['tool_failures']})"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="neuro-verifier")
    sub = parser.add_subparsers(dest="command", required=True)

    verify_p = sub.add_parser("verify", help="Verify a computational neuroscience claim")
    verify_p.add_argument("claim", help="Claim or equation to verify")
    verify_p.add_argument("--mode", choices=["baseline", "batched_only", "optimized"], default="optimized")
    verify_p.add_argument("--session", default=None, help="Conversation session id")
    verify_p.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output")

    traces_p = sub.add_parser("traces", help="Inspect recent local JSONL traces")
    traces_p.add_argument("--limit", type=int, default=10)

    args = parser.parse_args(argv)
    settings = load_settings()

    if args.command == "traces":
        _show_traces(settings.trace_log_path, args.limit)
        return 0

    agent = NeuroVerifierAgent(settings=settings)
    try:
        result = agent.verify(claim=args.claim, session_id=args.session, mode=args.mode)
    finally:
        # Make sure queued envelopes are sent before the process exits
        flush_sentry(timeout=10.0)
    payload = result.to_dict()
    if args.as_json:
        print(json.dumps(payload, indent=2))
    else:
        _print_result(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
