"""FastAPI web server and single page interface for NeuroVerifier Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from neuro_verifier.agent import NeuroVerifierAgent
from neuro_verifier.config import load_settings

app = FastAPI(title="NeuroVerifier Agent", version="0.1.0")

BENCHMARK_PATH = Path(__file__).resolve().parents[2] / "benchmarks" / "claims.json"


class VerifyRequest(BaseModel):
    claim: str = Field(..., min_length=5, max_length=2000)
    mode: str = Field(default="optimized", pattern="^(baseline|batched_only|optimized)$")
    session_id: str | None = None


def _get_agent() -> NeuroVerifierAgent:
    return NeuroVerifierAgent(settings=load_settings())


@app.get("/health")
def health() -> dict[str, Any]:
    settings = load_settings()
    return {
        "status": "ok",
        "model": settings.gemini_model,
        "sentry_enabled": bool(settings.sentry_dsn),
    }


@app.get("/api/claims")
def list_claims() -> dict[str, Any]:
    if not BENCHMARK_PATH.exists():
        return {"claims": []}
    return {"claims": json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))}


@app.get("/api/traces")
def list_traces(limit: int = 20) -> dict[str, Any]:
    settings = load_settings()
    path = settings.trace_log_path
    if not path.exists():
        return {"traces": []}
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    entries = [json.loads(ln) for ln in lines[-max(1, min(limit, 100)):]]
    entries.reverse()
    return {"traces": entries}


@app.post("/api/verify")
def verify_claim(req: VerifyRequest) -> dict[str, Any]:
    try:
        agent = _get_agent()
        result = agent.verify(
            claim=req.claim,
            session_id=req.session_id,
            mode=req.mode,
        )
        return result.to_dict()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NeuroVerifier Agent</title>
<style>
  :root {
    --bg: #0f1419;
    --panel: #182026;
    --border: #2a3640;
    --text: #e6edf3;
    --muted: #8b9bb0;
    --accent: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --err: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  .wrap { max-width: 980px; margin: 0 auto; padding: 28px 20px 60px; }
  h1 { margin: 0 0 6px; font-size: 26px; letter-spacing: -0.02em; }
  .sub { color: var(--muted); margin: 0 0 24px; font-size: 14px; }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px;
    margin-bottom: 18px;
  }
  label { display: block; font-size: 13px; color: var(--muted); margin-bottom: 6px; }
  textarea {
    width: 100%;
    min-height: 92px;
    background: #10161c;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    font-size: 14px;
    font-family: inherit;
    resize: vertical;
  }
  .row { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin-top: 12px; }
  select, input[type="text"] {
    background: #10161c;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 13px;
  }
  button {
    background: var(--accent);
    color: #08121a;
    border: 0;
    border-radius: 8px;
    padding: 9px 16px;
    font-weight: 600;
    cursor: pointer;
    font-size: 14px;
  }
  button:disabled { opacity: 0.5; cursor: wait; }
  .presets { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
  .preset {
    background: #10161c;
    color: var(--text);
    border: 1px solid var(--border);
    font-weight: 400;
    font-size: 12px;
    padding: 6px 10px;
  }
  .badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
  }
  .verified { background: rgba(34, 197, 94, 0.16); color: var(--ok); }
  .refuted { background: rgba(239, 68, 68, 0.16); color: var(--err); }
  .needs_revision { background: rgba(245, 158, 11, 0.16); color: var(--warn); }
  .metrics {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
    gap: 10px;
    margin: 14px 0;
  }
  .metric {
    background: #10161c;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
  }
  .metric .k { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  .metric .v { font-size: 18px; font-weight: 600; margin-top: 2px; }
  .span-row {
    display: grid;
    grid-template-columns: 220px 1fr 80px 70px;
    gap: 10px;
    padding: 7px 10px;
    border-bottom: 1px solid var(--border);
    font-size: 13px;
    font-family: ui-monospace, SFMono-Regular, monospace;
  }
  .span-err { color: var(--err); }
  pre {
    background: #10161c;
    padding: 12px;
    border-radius: 8px;
    overflow-x: auto;
    font-size: 12px;
  }
</style>
</head>
<body>
<div class="wrap">
  <h1>NeuroVerifier Agent</h1>
  <p class="sub">Computational neuroscience claim verifier with Python simulation, SymPy algebra, OpenAlex literature search, and Sentry v3 Agent Tracing.</p>

  <div class="card">
    <label>Benchmark presets</label>
    <div id="presets" class="presets"></div>
    <label for="claim">Claim or equation to verify</label>
    <textarea id="claim" placeholder="Enter a computational neuroscience claim or equation..."></textarea>
    <div class="row">
      <select id="mode">
        <option value="optimized">optimized</option>
        <option value="batched_only">batched_only</option>
        <option value="baseline">baseline</option>
      </select>
      <input id="session" type="text" placeholder="Optional session id">
      <button id="runBtn" onclick="runVerify()">Verify Claim</button>
      <span id="status" style="color: var(--muted); font-size: 13px;"></span>
    </div>
  </div>

  <div id="resultCard" class="card" style="display:none;">
    <div style="display:flex; justify-content:space-between; align-items:center; gap:12px;">
      <span id="verdictBadge" class="badge"></span>
      <span id="sessionMeta" style="color:var(--muted); font-size:12px;"></span>
    </div>
    <p id="summary" style="margin-top:12px;"></p>
    <div id="metrics" class="metrics"></div>
    <label>Key measured numbers</label>
    <pre id="numbers"></pre>
    <label>Citations</label>
    <ul id="citations"></ul>
    <label>Sentry AI Span Trace</label>
    <div id="spans"></div>
  </div>
</div>
<script>
async function loadPresets() {
  const res = await fetch('/api/claims');
  const data = await res.json();
  const box = document.getElementById('presets');
  for (const item of data.claims || []) {
    const btn = document.createElement('button');
    btn.className = 'preset';
    btn.textContent = item.id;
    btn.onclick = () => { document.getElementById('claim').value = item.claim; };
    box.appendChild(btn);
  }
}

async function runVerify() {
  const claim = document.getElementById('claim').value.trim();
  if (!claim) return;
  const mode = document.getElementById('mode').value;
  const session = document.getElementById('session').value.trim() || null;
  const btn = document.getElementById('runBtn');
  const status = document.getElementById('status');
  btn.disabled = true;
  status.textContent = 'Running verification tools and model loop...';
  try {
    const res = await fetch('/api/verify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ claim, mode, session_id: session })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Verification failed');
    renderResult(data);
    status.textContent = 'Done';
  } catch (err) {
    status.textContent = 'Error: ' + err.message;
  } finally {
    btn.disabled = false;
  }
}

function renderResult(data) {
  document.getElementById('resultCard').style.display = 'block';
  const badge = document.getElementById('verdictBadge');
  badge.className = 'badge ' + data.verdict;
  badge.textContent = data.verdict;
  document.getElementById('sessionMeta').textContent = 'session: ' + data.session_id + ' | mode: ' + data.mode;
  document.getElementById('summary').textContent = data.summary;
  document.getElementById('numbers').textContent = JSON.stringify(data.key_numbers || {}, null, 2);

  const m = data.metrics;
  const items = [
    ['Total ms', m.duration_ms],
    ['Model ms', m.model_latency_ms],
    ['Tool ms', m.tool_latency_ms],
    ['Tokens', m.input_tokens + ' / ' + m.output_tokens],
    ['Calls', m.model_calls + 'm / ' + m.tool_calls + 't'],
    ['Tool errors', m.tool_failures]
  ];
  document.getElementById('metrics').innerHTML = items
    .map(([k, v]) => '<div class="metric"><div class="k">' + k + '</div><div class="v">' + v + '</div></div>')
    .join('');

  const ul = document.getElementById('citations');
  ul.innerHTML = '';
  for (const c of data.citations || []) {
    const li = document.createElement('li');
    li.textContent = c;
    ul.appendChild(li);
  }

  const sp = document.getElementById('spans');
  sp.innerHTML = (data.spans || []).map(s => {
    const cls = s.status === 'error' ? 'span-row span-err' : 'span-row';
    const errText = s.error_type ? (' [' + s.error_type + ']') : '';
    return '<div class="' + cls + '"><span>' + s.op + '</span><span>' + s.name + errText + '</span><span>' + s.duration_ms + ' ms</span><span>' + s.status + '</span></div>';
  }).join('');
}

loadPresets();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(content=HTML_PAGE)
