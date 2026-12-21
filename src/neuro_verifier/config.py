"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    gemini_model: str
    sentry_dsn: str
    sentry_environment: str
    sentry_traces_sample_rate: float
    trace_log_path: Path
    simulation_timeout_sec: float
    max_agent_steps: int


def load_settings() -> Settings:
    return Settings(
        gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
        gemini_model=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        sentry_dsn=os.environ.get("SENTRY_DSN", "").strip(),
        sentry_environment=os.environ.get("SENTRY_ENVIRONMENT", "development"),
        sentry_traces_sample_rate=float(os.environ.get("SENTRY_TRACES_SAMPLE_RATE", "1.0")),
        trace_log_path=Path(os.environ.get("TRACE_LOG_PATH", "traces/local_traces.jsonl")),
        simulation_timeout_sec=float(os.environ.get("SIMULATION_TIMEOUT_SEC", "10.0")),
        max_agent_steps=int(os.environ.get("MAX_AGENT_STEPS", "8")),
    )
