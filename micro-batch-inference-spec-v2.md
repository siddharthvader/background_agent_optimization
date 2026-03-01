# Micro-Batch Inference for Background Coding Agents — Build Spec (v2)

## Purpose

Build a working demo that proves: **"Background coding agents waste money on inference because they use infrastructure designed for interactive use. A purpose-built scheduler can deliver the same work for 2-3x less GPU cost."**

This version uses **real coding agents** (OpenCode) doing **real coding tasks** — not simulated agents. This makes the demo dramatically more credible.

## What We're Building

A side-by-side comparison of two modes serving 10 real OpenCode agent instances doing real coding tasks on the same GPU:

- **Mode A (Baseline):** Agents hit vLLM directly. No coordination. This mimics "10 agents independently calling a Baseten endpoint."
- **Mode B (Optimized):** Agents hit an intelligent proxy that batches requests, shares prefixes, and priority-schedules. The proxy forwards to the same vLLM instance.

Same GPU. Same model. Same tasks. Same real coding agent. The only difference is the proxy layer.

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│             10x OpenCode Instances                       │
│  Each in its own git worktree, running non-interactive   │
│  opencode run "Fix bug X in file Y" --format json       │
│  All configured to hit the proxy at localhost:9000       │
└────────────────────────┬─────────────────────────────────┘
                         │  OpenAI-compatible /v1/chat/completions
                         ▼
┌──────────────────────────────────────────────────────────┐
│              Inference Proxy (FastAPI)                    │
│  OpenAI-compatible API that all agents talk to           │
│                                                          │
│  Mode A: Passthrough — forward to vLLM immediately       │
│  Mode B: Optimized — accumulation window, prefix-aware   │
│          batching, priority scheduling                   │
│                                                          │
│  Logs every request: timestamps, token counts,           │
│  queue depth, batch sizes, wait times                    │
└────────────────────────┬─────────────────────────────────┘
                         │  OpenAI-compatible /v1/chat/completions
                         ▼
┌──────────────────────────────────────────────────────────┐
│              vLLM OpenAI-Compatible Server                │
│  Model: Qwen2.5-Coder-32B-Instruct                      │
│  GPU: 1x A100-80GB                                       │
│  --enable-prefix-caching --max-num-seqs 64              │
│  Port 8000                                               │
└──────────────────────────────────────────────────────────┘
```

The proxy is **transparent** — it speaks the same OpenAI-compatible API on both sides. OpenCode doesn't know or care that it's talking to a proxy instead of a real API.

## Tech Stack

- **OpenCode** (installed via `npm i -g opencode-ai@latest` or brew) as the real coding agent
- **Python 3.11+** with FastAPI for the proxy
- **vLLM** for inference serving
- **Git worktrees** for isolated agent workspaces (so 10 agents don't clobber each other)
- **Rich** for terminal dashboard during the run
- **Qwen2.5-Coder-32B-Instruct** (or 7B for testing)

## Directory Structure

```
micro-batch-demo/
├── README.md
├── pyproject.toml
│
├── proxy/
│   ├── __init__.py
│   ├── server.py              # FastAPI OpenAI-compatible proxy
│   ├── passthrough.py         # Mode A scheduler: forward immediately
│   ├── optimized.py           # Mode B scheduler: batch + prefix + priority
│   └── metrics.py             # Request logging and metrics collection
│
├── orchestrator/
│   ├── __init__.py
│   ├── setup_worktrees.sh     # Create 10 git worktrees with opencode.json configs
│   ├── run_agents.py          # Kick off 10 OpenCode instances in parallel
│   ├── tasks.py               # 10 coding task definitions (prompts + target files)
│   └── teardown_worktrees.sh  # Clean up worktrees
│
├── dashboard/
│   ├── __init__.py
│   └── live.py                # Rich terminal dashboard reading from proxy metrics
│
├── target_repo/               # The repo all agents work on (a small Python project)
│   ├── src/
│   │   ├── auth.py
│   │   ├── tasks.py
│   │   ├── users.py
│   │   ├── notifications.py
│   │   ├── database.py
│   │   ├── validators.py
│   │   ├── middleware.py
│   │   ├── cache.py
│   │   ├── search.py
│   │   └── reports.py
│   └── tests/
│       └── ...                # Skeleton tests for agents to fix/extend
│
├── run_baseline.py            # Run Mode A
├── run_optimized.py           # Run Mode B
└── run_comparison.py          # Run both, produce comparison table
```

---

## Component Specs

### 1. Target Repository (`target_repo/`)

Create a small but realistic Python project — a task management API. This is the codebase all 10 agents will work on. It should:

- Be a real, runnable Python project (FastAPI + SQLAlchemy or similar)
- Have ~10 source files, each 80-200 lines
- Have intentional bugs or missing features that serve as tasks
- Have a test suite that agents can run (`pytest`)
- Be initialized as a git repo so we can create worktrees

Each source file should have a clear, isolated issue that one agent can fix independently (so agents don't conflict). Examples:

```python
# src/auth.py — Bug: JWT token expiry check is inverted (< instead of >)
# src/tasks.py — Missing: No input validation on task creation
# src/users.py — Bug: Password hashing uses MD5 instead of bcrypt
# src/notifications.py — Missing: No rate limiting on email sends
# src/database.py — Bug: Connection pool not being closed properly
# src/validators.py — Missing: Email validation regex is too permissive
# src/middleware.py — Bug: CORS middleware allows all origins in production
# src/cache.py — Missing: No TTL on cached items (they persist forever)
# src/search.py — Bug: SQL injection vulnerability in search query
# src/reports.py — Missing: No pagination on report generation endpoint
```

### 2. Coding Tasks (`orchestrator/tasks.py`)

Each task is a prompt that will be passed to `opencode run`:

```python
TASKS = [
    {
        "id": 1,
        "worktree": "agent-01",
        "prompt": (
            "There's a bug in src/auth.py — the JWT token expiry check is inverted. "
            "The condition checks if the token expiry time is LESS than the current time, "
            "but it should check if it's GREATER than. Find the bug, fix it, and make sure "
            "the existing tests in tests/test_auth.py pass. Run the tests to verify."
        ),
    },
    {
        "id": 2,
        "worktree": "agent-02",
        "prompt": (
            "src/tasks.py is missing input validation on the create_task endpoint. "
            "Add Pydantic validation to ensure: title is 1-200 chars, description is "
            "optional but max 2000 chars, status must be one of PENDING/IN_PROGRESS/DONE. "
            "Add tests for the validation. Run the tests to verify."
        ),
    },
    # ... 8 more tasks, one per source file
]
```

### 3. Git Worktree Setup (`orchestrator/setup_worktrees.sh`)

Each OpenCode agent needs its own copy of the repo so they don't conflict. Git worktrees are perfect — they share the same .git but have independent working directories.

```bash
#!/bin/bash
# setup_worktrees.sh — Create 10 worktrees, each with its own opencode.json

set -e

REPO_DIR="target_repo"
PROXY_URL="${PROXY_URL:-http://localhost:9000/v1}"
MODEL_NAME="${MODEL_NAME:-proxy/qwen2.5-coder-32b}"

cd "$REPO_DIR"

# Make sure we're on main
git checkout main

for i in $(seq -w 1 10); do
    WORKTREE="../worktrees/agent-${i}"
    BRANCH="agent-${i}"

    # Create branch and worktree
    git branch -f "$BRANCH" main
    git worktree add "$WORKTREE" "$BRANCH" 2>/dev/null || true

    # Write opencode.json pointing at our proxy
    cat > "${WORKTREE}/opencode.json" << EOF
{
    "\$schema": "https://opencode.ai/config.json",
    "model": "${MODEL_NAME}",
    "provider": {
        "proxy": {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Inference Proxy",
            "options": {
                "baseURL": "${PROXY_URL}",
                "apiKey": "dummy-key-not-needed"
            },
            "models": {
                "qwen2.5-coder-32b": {
                    "name": "Qwen2.5-Coder-32B via Proxy"
                }
            }
        }
    }
}
EOF

    # Write auth.json so OpenCode doesn't prompt for login
    mkdir -p "${WORKTREE}/.config/opencode" 2>/dev/null || true

    echo "  Created worktree: $WORKTREE"
done

echo "Done. 10 worktrees ready."
```

### 4. Agent Orchestrator (`orchestrator/run_agents.py`)

Kicks off 10 OpenCode instances in parallel and monitors them.

```python
# orchestrator/run_agents.py
import asyncio
import subprocess
import time
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from tasks import TASKS

@dataclass
class AgentResult:
    agent_id: int
    task_prompt: str
    exit_code: int
    wall_time_sec: float
    stdout: str
    stderr: str
    # Parsed from --format json output if available
    tokens_in: Optional[int] = None
    tokens_out: Optional[int] = None

async def run_single_agent(task: dict) -> AgentResult:
    """
    Run a single OpenCode agent in non-interactive mode.

    opencode run "<prompt>" --format json

    Non-interactive mode auto-approves all permissions and exits
    when done. --format json gives us structured output including
    token usage.
    """
    worktree_path = Path(f"worktrees/{task['worktree']}")

    start_time = time.time()

    proc = await asyncio.create_subprocess_exec(
        "opencode", "run", task["prompt"],
        "--format", "json",
        cwd=str(worktree_path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        # Set env vars so OpenCode uses our proxy
        # Alternative to opencode.json if that's easier
        env={
            **dict(__import__('os').environ),
            "OPENAI_BASE_URL": "http://localhost:9000/v1",
            "OPENAI_API_KEY": "dummy-key",
        }
    )

    stdout, stderr = await proc.communicate()
    wall_time = time.time() - start_time

    # Try to parse token usage from JSON output
    tokens_in = None
    tokens_out = None
    try:
        output = json.loads(stdout.decode())
        # OpenCode JSON format may include usage stats
        # Adjust parsing based on actual output format
    except (json.JSONDecodeError, KeyError):
        pass

    return AgentResult(
        agent_id=task["id"],
        task_prompt=task["prompt"],
        exit_code=proc.returncode,
        wall_time_sec=wall_time,
        stdout=stdout.decode(),
        stderr=stderr.decode(),
        tokens_in=tokens_in,
        tokens_out=tokens_out,
    )

async def run_all_agents(tasks: list[dict]) -> list[AgentResult]:
    """Run all agents concurrently and collect results."""
    print(f"Starting {len(tasks)} agents in parallel...")
    start = time.time()

    results = await asyncio.gather(
        *[run_single_agent(task) for task in tasks],
        return_exceptions=True,
    )

    total_time = time.time() - start
    print(f"All agents completed in {total_time:.1f}s")

    # Handle any exceptions
    clean_results = []
    for i, r in enumerate(results):
        if isinstance(r, Exception):
            print(f"  Agent {i+1} failed: {r}")
            clean_results.append(AgentResult(
                agent_id=i+1, task_prompt=tasks[i]["prompt"],
                exit_code=-1, wall_time_sec=0,
                stdout="", stderr=str(r),
            ))
        else:
            status = "✅" if r.exit_code == 0 else "❌"
            print(f"  Agent {r.agent_id}: {status} ({r.wall_time_sec:.1f}s)")
            clean_results.append(r)

    return clean_results

if __name__ == "__main__":
    results = asyncio.run(run_all_agents(TASKS))
```

### 5. Inference Proxy — The Core Demo (`proxy/server.py`)

This is a **transparent OpenAI-compatible proxy**. It receives `/v1/chat/completions` requests from OpenCode, optionally batches/optimizes them, and forwards to vLLM. It's the only thing that changes between Mode A and Mode B.

```python
# proxy/server.py
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
import httpx
import time
import asyncio
import json
import hashlib
from contextlib import asynccontextmanager
from metrics import MetricsCollector
from optimized import OptimizedScheduler
from passthrough import PassthroughScheduler

app = FastAPI()
metrics = MetricsCollector()
scheduler = None  # Set at startup based on mode
vllm_client = None

# Config — set via env or args
VLLM_URL = "http://localhost:8000/v1"
MODE = "passthrough"  # or "optimized"

@asynccontextmanager
async def lifespan(app: FastAPI):
    global scheduler, vllm_client
    vllm_client = httpx.AsyncClient(base_url=VLLM_URL, timeout=120.0)

    if MODE == "optimized":
        scheduler = OptimizedScheduler(vllm_client, metrics)
        await scheduler.start()
    else:
        scheduler = PassthroughScheduler(vllm_client, metrics)

    yield
    await vllm_client.aclose()
    if hasattr(scheduler, 'stop'):
        await scheduler.stop()

app = FastAPI(lifespan=lifespan)

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """
    OpenAI-compatible chat completions endpoint.
    This is what OpenCode hits. We intercept, optionally batch,
    and forward to vLLM.
    """
    body = await request.json()

    # Extract metadata for scheduling decisions
    messages = body.get("messages", [])
    prefix_hash = _compute_prefix_hash(messages)
    request_id = f"req-{time.monotonic_ns()}"

    # Record arrival
    metrics.record_request_arrival(
        request_id=request_id,
        prefix_hash=prefix_hash,
        message_count=len(messages),
        timestamp=time.time(),
    )

    # Check if streaming is requested
    stream = body.get("stream", False)

    if stream:
        # For streaming requests, we can't easily batch, so pass through
        # (This is fine — the key optimization is on non-streaming requests,
        #  which is what OpenCode uses in non-interactive mode)
        return await _proxy_streaming(body, request_id)
    else:
        # Non-streaming: this is where batching helps
        response = await scheduler.submit(request_id, prefix_hash, body)
        metrics.record_request_complete(
            request_id=request_id,
            response=response,
            timestamp=time.time(),
        )
        return JSONResponse(content=response)

@app.get("/v1/models")
async def list_models():
    """Proxy the models endpoint so OpenCode can discover available models."""
    response = await vllm_client.get("/v1/models")
    return JSONResponse(content=response.json())

@app.get("/metrics")
async def get_metrics():
    """Endpoint for the dashboard to poll."""
    return JSONResponse(content=metrics.snapshot_dict())

async def _proxy_streaming(body: dict, request_id: str):
    """Pass-through streaming for requests that need it."""
    async def stream_generator():
        async with vllm_client.stream(
            "POST", "/v1/chat/completions", json=body
        ) as response:
            async for chunk in response.aiter_bytes():
                yield chunk
    return StreamingResponse(stream_generator(), media_type="text/event-stream")

def _compute_prefix_hash(messages: list) -> str:
    """
    Compute a hash of the "shared prefix" portion of the messages.
    For coding agents on the same repo, the system prompt and initial
    context tend to be identical. We hash the first N messages to
    detect this shared prefix.

    This lets the optimized scheduler group requests with the same
    prefix together, maximizing vLLM's prefix cache hit rate.
    """
    # Hash the system message + first user message (typically repo context)
    prefix_parts = []
    for msg in messages[:2]:  # System prompt + initial context
        prefix_parts.append(f"{msg.get('role', '')}:{msg.get('content', '')}")
    prefix_str = "||".join(prefix_parts)
    return hashlib.md5(prefix_str.encode()).hexdigest()[:12]
```

### 6. Passthrough Scheduler (`proxy/passthrough.py`)

Mode A. Immediately forwards every request to vLLM with zero batching.

```python
# proxy/passthrough.py
class PassthroughScheduler:
    """Mode A: Forward every request immediately. No optimization."""

    def __init__(self, vllm_client, metrics):
        self.client = vllm_client
        self.metrics = metrics

    async def submit(self, request_id: str, prefix_hash: str, body: dict) -> dict:
        self.metrics.record_batch(size=1)

        response = await self.client.post(
            "/v1/chat/completions",
            json=body,
        )
        response.raise_for_status()
        return response.json()
```

### 7. Optimized Scheduler (`proxy/optimized.py`)

Mode B. The core IP. Three optimizations layered on top of each other.

```python
# proxy/optimized.py
import asyncio
import time
from collections import defaultdict

class OptimizedScheduler:
    """
    Mode B: Background-agent-aware scheduler.

    Optimization 1 — Accumulation Window:
      Buffer requests for N ms before dispatching. Background agents
      can tolerate this. Fills batches more consistently.

    Optimization 2 — Prefix-Aware Grouping:
      Group requests with the same prefix hash together in the same
      dispatch window. This maximizes vLLM's automatic prefix cache
      (APC) hit rate, because APC works best when same-prefix requests
      arrive close together in time.

    Optimization 3 — Concurrent Dispatch:
      Send all accumulated requests to vLLM simultaneously so they
      land in the same continuous batch. vLLM's internal scheduler
      then processes them together, sharing KV cache for common prefixes.
    """

    def __init__(self, vllm_client, metrics, config=None):
        self.client = vllm_client
        self.metrics = metrics

        # Tunable parameters
        self.accumulation_window_ms = 250   # Wait up to 250ms to fill batch
        self.max_batch_size = 16

        self.queue = asyncio.Queue()
        self.pending = {}  # request_id -> asyncio.Future
        self._task = None

    async def start(self):
        self._task = asyncio.create_task(self._dispatch_loop())

    async def stop(self):
        if self._task:
            self._task.cancel()

    async def submit(self, request_id: str, prefix_hash: str, body: dict) -> dict:
        """Submit a request. Returns when the response is ready."""
        future = asyncio.get_event_loop().create_future()
        self.pending[request_id] = future
        await self.queue.put((request_id, prefix_hash, body))
        return await future

    async def _dispatch_loop(self):
        while True:
            batch = []

            # Wait for first request
            item = await self.queue.get()
            batch.append(item)

            # Accumulation window: collect more for N ms
            deadline = time.time() + (self.accumulation_window_ms / 1000)
            while time.time() < deadline and len(batch) < self.max_batch_size:
                try:
                    remaining = deadline - time.time()
                    item = await asyncio.wait_for(
                        self.queue.get(), timeout=max(0.001, remaining)
                    )
                    batch.append(item)
                except asyncio.TimeoutError:
                    break

            self.metrics.record_batch(size=len(batch))

            # Sort by prefix_hash so same-prefix requests are adjacent.
            # This doesn't change vLLM behavior directly, but if we
            # ever add explicit prefix grouping it helps.
            batch.sort(key=lambda x: x[1])  # Sort by prefix_hash

            # Dispatch all requests concurrently.
            # Key insight: by sending them at the same instant, they
            # land in vLLM's continuous batch together, maximizing
            # GPU utilization and prefix cache sharing.
            tasks = [
                self._execute(req_id, body)
                for req_id, prefix_hash, body in batch
            ]
            await asyncio.gather(*tasks)

    async def _execute(self, request_id: str, body: dict):
        try:
            response = await self.client.post(
                "/v1/chat/completions",
                json=body,
            )
            response.raise_for_status()
            result = response.json()
            self.pending[request_id].set_result(result)
        except Exception as e:
            if request_id in self.pending:
                self.pending[request_id].set_exception(e)
        finally:
            self.pending.pop(request_id, None)
```

### 8. Metrics Collection (`proxy/metrics.py`)

Every request through the proxy is logged. This is the source of truth for the comparison.

```python
# proxy/metrics.py
import time
import json
import threading
from dataclasses import dataclass, field
from collections import deque
from pathlib import Path

@dataclass
class RequestLog:
    request_id: str
    prefix_hash: str
    arrived_at: float
    dispatched_at: float | None = None
    completed_at: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    queue_wait_ms: float = 0
    llm_latency_ms: float = 0

class MetricsCollector:
    def __init__(self):
        self.requests: dict[str, RequestLog] = {}
        self.batch_sizes: list[int] = []
        self.start_time = time.time()
        self._lock = threading.Lock()

    def record_request_arrival(self, request_id, prefix_hash, message_count, timestamp):
        with self._lock:
            self.requests[request_id] = RequestLog(
                request_id=request_id,
                prefix_hash=prefix_hash,
                arrived_at=timestamp,
            )

    def record_batch(self, size: int):
        with self._lock:
            self.batch_sizes.append(size)
            # Mark dispatched time for requests in this batch
            # (In practice, we'd need to know which requests are in the batch)

    def record_request_complete(self, request_id, response, timestamp):
        with self._lock:
            if request_id in self.requests:
                req = self.requests[request_id]
                req.completed_at = timestamp
                req.llm_latency_ms = (timestamp - req.arrived_at) * 1000

                usage = response.get("usage", {})
                req.prompt_tokens = usage.get("prompt_tokens", 0)
                req.completion_tokens = usage.get("completion_tokens", 0)
                req.total_tokens = usage.get("total_tokens", 0)

    def snapshot_dict(self) -> dict:
        with self._lock:
            completed = [r for r in self.requests.values() if r.completed_at]
            elapsed = time.time() - self.start_time

            total_prompt_tokens = sum(r.prompt_tokens for r in completed)
            total_completion_tokens = sum(r.completion_tokens for r in completed)
            avg_latency = (
                sum(r.llm_latency_ms for r in completed) / len(completed)
                if completed else 0
            )
            avg_batch = (
                sum(self.batch_sizes) / len(self.batch_sizes)
                if self.batch_sizes else 0
            )

            # Group by prefix_hash to show prefix sharing
            prefix_counts = {}
            for r in completed:
                prefix_counts[r.prefix_hash] = prefix_counts.get(r.prefix_hash, 0) + 1

            return {
                "elapsed_sec": elapsed,
                "total_requests": len(self.requests),
                "completed_requests": len(completed),
                "in_flight": len(self.requests) - len(completed),
                "total_prompt_tokens": total_prompt_tokens,
                "total_completion_tokens": total_completion_tokens,
                "total_tokens": total_prompt_tokens + total_completion_tokens,
                "tokens_per_sec": total_completion_tokens / elapsed if elapsed > 0 else 0,
                "avg_latency_ms": avg_latency,
                "avg_batch_size": avg_batch,
                "batch_count": len(self.batch_sizes),
                "batch_sizes": self.batch_sizes[-20:],  # Last 20
                "unique_prefixes": len(prefix_counts),
                "prefix_distribution": prefix_counts,
            }

    def save_to_file(self, path: str):
        """Save full request log for post-hoc analysis."""
        with self._lock:
            data = {
                "summary": self.snapshot_dict(),
                "requests": [
                    {
                        "request_id": r.request_id,
                        "prefix_hash": r.prefix_hash,
                        "arrived_at": r.arrived_at,
                        "completed_at": r.completed_at,
                        "prompt_tokens": r.prompt_tokens,
                        "completion_tokens": r.completion_tokens,
                        "llm_latency_ms": r.llm_latency_ms,
                    }
                    for r in self.requests.values()
                ],
                "batch_sizes": self.batch_sizes,
            }
        Path(path).write_text(json.dumps(data, indent=2))
```

### 9. Entry Points

**`run_baseline.py`:**
```python
#!/usr/bin/env python3
"""Run Mode A: Passthrough proxy, no optimization."""
import asyncio
import subprocess
import sys

async def main():
    # 1. Start proxy in passthrough mode
    proxy = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "uvicorn",
        "proxy.server:app",
        "--port", "9000",
        "--host", "0.0.0.0",
        env={**dict(__import__('os').environ), "PROXY_MODE": "passthrough"},
    )

    await asyncio.sleep(2)  # Wait for proxy to start

    # 2. Run all agents in parallel
    from orchestrator.run_agents import run_all_agents
    from orchestrator.tasks import TASKS
    results = await run_all_agents(TASKS)

    # 3. Fetch final metrics from proxy
    import httpx
    async with httpx.AsyncClient() as client:
        metrics = (await client.get("http://localhost:9000/metrics")).json()

    # 4. Save results
    import json
    Path("results_baseline.json").write_text(json.dumps({
        "mode": "baseline",
        "agent_results": [vars(r) for r in results],
        "proxy_metrics": metrics,
    }, indent=2))

    # 5. Shut down proxy
    proxy.terminate()

    print("\n=== BASELINE COMPLETE ===")
    print(f"Total time: {metrics['elapsed_sec']:.1f}s")
    print(f"Total tokens: {metrics['total_tokens']}")
    print(f"Avg batch size: {metrics['avg_batch_size']:.1f}")
    print(f"Tokens/sec: {metrics['tokens_per_sec']:.1f}")

if __name__ == "__main__":
    asyncio.run(main())
```

**`run_optimized.py`:** Same thing but with `PROXY_MODE=optimized`.

**`run_comparison.py`:**
1. Reset all worktrees to clean state (`git checkout .` in each)
2. Run baseline, save results
3. Reset worktrees again
4. Run optimized, save results
5. Print side-by-side comparison

### 10. vLLM Server Configuration

```bash
# Start vLLM — same config for both modes
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-Coder-32B-Instruct \
    --tensor-parallel-size 1 \
    --max-num-seqs 64 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.90 \
    --max-model-len 16384 \
    --port 8000

# For testing on smaller GPU:
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-Coder-7B-Instruct \
    --max-num-seqs 32 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.90 \
    --max-model-len 8192 \
    --port 8000
```

---

## OpenCode Configuration Notes

OpenCode supports custom OpenAI-compatible providers. Each worktree gets an `opencode.json`:

```json
{
    "$schema": "https://opencode.ai/config.json",
    "model": "proxy/qwen2.5-coder-32b",
    "provider": {
        "proxy": {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Inference Proxy",
            "options": {
                "baseURL": "http://localhost:9000/v1"
            },
            "models": {
                "qwen2.5-coder-32b": {
                    "name": "Qwen2.5-Coder-32B"
                }
            }
        }
    }
}
```

**Non-interactive mode:** `opencode run "your prompt" --format json`
- Auto-approves all permissions
- Processes prompt, outputs result, exits
- `--format json` gives structured output for parsing

**Known issue:** There's a GitHub issue (#5674) about `@ai-sdk/openai-compatible` not always forwarding `baseURL` correctly. If this is still broken, **alternative approach**: set `OPENAI_BASE_URL=http://localhost:9000/v1` and `OPENAI_API_KEY=dummy` as environment variables, and configure OpenCode to use the built-in OpenAI provider. vLLM and the proxy both speak OpenAI-compatible, so this works transparently.

**Alternative agent option if OpenCode has issues:** Use **Codex CLI** (`openai/codex`) which supports `OPENAI_BASE_URL` env var natively:
```bash
OPENAI_BASE_URL=http://localhost:9000/v1 codex --approval-mode full-auto "Fix the bug in src/auth.py"
```
Or use **aider** which also supports `--openai-api-base`:
```bash
aider --openai-api-base http://localhost:9000/v1 --model qwen2.5-coder-32b "Fix the JWT expiry check in auth.py"
```

---

## What Metrics to Compare

The proxy logs everything. After both runs, produce this table:

```
╔════════════════════════════════════════════════════════════╗
║              COMPARISON: REAL CODING AGENTS                ║
╠════════════════════════════════════════════════════════════╣
║ Metric                 │ Baseline   │ Optimized  │  Δ     ║
║────────────────────────┼────────────┼────────────┼────────║
║ Tasks completed (of 10)│  10        │  10        │   =    ║
║ Total wall time        │  18m 22s   │  8m 45s    │ 2.1x  ║
║ Total LLM requests     │  74        │  72        │  ~=    ║
║ Total tokens generated │  42,300    │  41,800    │  ~=    ║
║ Avg tokens/sec (proxy) │  38.4      │  79.6      │ 2.1x  ║
║ Avg batch size         │  1.1       │  4.8       │ 4.4x  ║
║ Avg request latency    │  1,840ms   │  2,920ms   │ 1.6x  ║
║ P95 request latency    │  3,200ms   │  4,100ms   │ 1.3x  ║
║ Unique prefix hashes   │  1         │  1         │   =    ║
║ GPU time (est @$2/hr)  │  $0.61     │  $0.29     │ 2.1x  ║
╠════════════════════════════════════════════════════════════╣
║ KEY INSIGHT: Per-request latency increased 1.6x, but      ║
║ system throughput improved 2.1x. For background agents     ║
║ that don't need real-time responses, this is a pure win.  ║
║                                                            ║
║ At Stripe's scale (1000+ agent PRs/week), this would      ║
║ save ~$X,000/month in inference costs.                     ║
╚════════════════════════════════════════════════════════════╝
```

---

## Implementation Order

1. **target_repo/** — Build the small Python project with 10 intentional bugs. Init as git repo.
2. **proxy/server.py + passthrough.py + metrics.py** — Get the transparent proxy working. Verify you can point an OpenAI client at it and it forwards to vLLM (or a mock).
3. **orchestrator/setup_worktrees.sh** — Create 10 worktrees with OpenCode configs.
4. **Test one agent manually** — `cd worktrees/agent-01 && opencode run "Fix the JWT bug in src/auth.py"` — verify it works through the proxy.
5. **orchestrator/run_agents.py** — Parallelize all 10 agents.
6. **run_baseline.py** — End-to-end baseline run.
7. **proxy/optimized.py** — The interesting scheduler.
8. **run_optimized.py** — End-to-end optimized run.
9. **run_comparison.py** — Side-by-side comparison with the money table.
10. **dashboard/live.py** — Real-time terminal dashboard (nice to have).

---

## Fallback: Mock vLLM for Local Development

If you don't have GPU access yet, build a mock vLLM server:

```python
# mock_vllm.py — FastAPI app mimicking vLLM's OpenAI-compatible API
# Returns plausible code responses with realistic token counts
# Simulates latency (~50ms per 100 output tokens)
# Tracks concurrent requests to simulate batch effects
# Use this to test proxy logic and agent orchestration locally
```

This lets you develop and test the proxy + orchestrator + agents on a laptop. When ready, swap the mock for real vLLM on a GPU.

---

## Notes for Claude Code

- The proxy is the core deliverable — it's a ~200 line FastAPI app. Get this right.
- The OpenCode configuration is the trickiest part — test with ONE agent manually before scaling to 10.
- If `@ai-sdk/openai-compatible` has issues with baseURL forwarding, fall back to setting `OPENAI_BASE_URL` env var.
- Git worktrees are the cleanest way to run parallel agents on the same repo. Don't use separate git clones.
- All timing/metrics come from the PROXY, not from the agents. The proxy sees every request.
- The target repo should be small enough that agents finish in 2-5 minutes each, not 15+.
- Each task should be independent (different source files) so agents never conflict.
- For a compelling demo, the wall clock improvement should be > 1.5x. If it's not, increase the accumulation window or add more agents.
- Use `--format json` with OpenCode so you can parse the output programmatically.
- The comparison table at the end is the deliverable. Make it clean and unambiguous.
