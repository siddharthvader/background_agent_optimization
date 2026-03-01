"""
Test all three optimizations with detailed metrics.

Optimization 1: Accumulation window (batching)
Optimization 2: Prefix caching with hit rate tracking
Optimization 3: Priority scheduling based on agent state

Usage:
    modal run modal_test_optimizations.py
"""
import modal
import asyncio
import time
import json
import hashlib
import heapq
from dataclasses import dataclass, field
from enum import IntEnum

app = modal.App("test-all-optimizations")

MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"
VLLM_URL = "https://siddharthvader--vllm-inference-server-vllm-openai-server.modal.run"

image = modal.Image.debian_slim(python_version="3.11").pip_install("httpx")

# Shared system prompt - this is the "prefix" all agents share
SYSTEM_PROMPT = """You are a senior software engineer helping fix bugs in a SaaS Python API.
The codebase uses FastAPI, SQLAlchemy, Pydantic, and follows best practices.
Always explain the bug clearly, provide a working fix, and explain why it works."""

# Different tasks for different agents
AGENT_TASKS = [
    ("auth", "Fix JWT expiry check in auth.py - the comparison is inverted"),
    ("users", "Fix password hashing in users.py - replace MD5 with bcrypt"),
    ("teams", "Add email domain validation to team invites in teams.py"),
    ("billing", "Fix proration credit not being applied in billing.py"),
    ("api_keys", "Hash API keys before storage in api_keys.py"),
    ("webhooks", "Add exponential backoff retry to webhooks.py"),
    ("notifications", "Add rate limiting to notifications.py"),
    ("audit", "Redact PII before logging in audit_log.py"),
    ("rate_limit", "Fix race condition in rate_limiter.py"),
    ("search", "Fix SQL injection in search.py"),
]


class AgentPriority(IntEnum):
    CRITICAL = 0  # Mid-task, has momentum
    HIGH = 1      # Recently active
    NORMAL = 2    # Default
    LOW = 3       # Idle or just starting


@dataclass
class AgentState:
    agent_id: str
    requests_completed: int = 0
    last_request_time: float = 0
    task_burst_count: int = 0

    def get_priority(self) -> AgentPriority:
        now = time.time()
        time_since_last = now - self.last_request_time if self.last_request_time > 0 else float('inf')

        if self.requests_completed == 0 or time_since_last > 30:
            return AgentPriority.LOW
        if self.task_burst_count >= 2 and time_since_last < 5:
            return AgentPriority.CRITICAL
        if time_since_last < 15:
            return AgentPriority.HIGH
        return AgentPriority.NORMAL

    def record_request(self):
        now = time.time()
        if self.last_request_time > 0 and (now - self.last_request_time) > 10:
            self.task_burst_count = 0  # Reset burst if gap
        self.requests_completed += 1
        self.task_burst_count += 1
        self.last_request_time = now


@dataclass
class PrefixStats:
    prefix_hash: str
    first_request_time: float = 0
    request_count: int = 0
    first_request_latency_ms: float = 0
    subsequent_latencies_ms: list = field(default_factory=list)

    @property
    def avg_subsequent_latency(self) -> float:
        if not self.subsequent_latencies_ms:
            return 0
        return sum(self.subsequent_latencies_ms) / len(self.subsequent_latencies_ms)

    @property
    def cache_speedup(self) -> float:
        """How much faster are subsequent requests vs first (cache benefit)."""
        if not self.subsequent_latencies_ms or self.first_request_latency_ms == 0:
            return 1.0
        return self.first_request_latency_ms / self.avg_subsequent_latency


@app.function(image=image, timeout=1200)
async def run_optimized_test(
    num_agents: int = 10,
    requests_per_agent: int = 3,
    accumulation_ms: int = 250,
    enable_priority: bool = True,
):
    """Run test with all three optimizations."""
    import httpx

    # Tracking
    agent_states: dict[str, AgentState] = {}
    prefix_stats: dict[str, PrefixStats] = {}
    batch_sizes: list[int] = []
    all_results: list[dict] = []
    priority_decisions: list[dict] = []

    def get_agent_state(agent_id: str) -> AgentState:
        if agent_id not in agent_states:
            agent_states[agent_id] = AgentState(agent_id=agent_id)
        return agent_states[agent_id]

    def compute_prefix_hash(messages: list) -> str:
        # Hash just the system prompt (shared prefix)
        system_content = messages[0]["content"] if messages else ""
        return hashlib.md5(system_content.encode()).hexdigest()[:12]

    async def send_request(
        client: httpx.AsyncClient,
        agent_id: str,
        task_name: str,
        task_prompt: str,
        request_num: int,
    ) -> dict:
        """Send a single request with tracking."""

        # Build messages
        if request_num == 0:
            user_content = task_prompt
        else:
            user_content = f"Continue fixing {task_name}. This is follow-up #{request_num}."

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        prefix_hash = compute_prefix_hash(messages)

        # Initialize prefix tracking
        if prefix_hash not in prefix_stats:
            prefix_stats[prefix_hash] = PrefixStats(prefix_hash=prefix_hash)

        # Get priority (Optimization 3)
        state = get_agent_state(agent_id)
        priority = state.get_priority() if enable_priority else AgentPriority.NORMAL

        priority_decisions.append({
            "agent_id": agent_id,
            "request_num": request_num,
            "priority": priority.name,
            "requests_completed": state.requests_completed,
        })

        # Send request
        start = time.time()
        try:
            resp = await client.post(
                f"{VLLM_URL}/v1/chat/completions",
                json={
                    "model": MODEL_NAME,
                    "messages": messages,
                    "max_tokens": 200,
                },
                timeout=120.0,
            )
            end = time.time()
            latency_ms = (end - start) * 1000

            if resp.status_code == 200:
                data = resp.json()
                usage = data.get("usage", {})

                # Track prefix cache stats (Optimization 2)
                ps = prefix_stats[prefix_hash]
                ps.request_count += 1
                if ps.first_request_time == 0:
                    ps.first_request_time = start
                    ps.first_request_latency_ms = latency_ms
                else:
                    ps.subsequent_latencies_ms.append(latency_ms)

                # Update agent state (Optimization 3)
                state.record_request()

                return {
                    "success": True,
                    "agent_id": agent_id,
                    "task": task_name,
                    "request_num": request_num,
                    "priority": priority.name,
                    "prefix_hash": prefix_hash,
                    "latency_ms": latency_ms,
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "is_first_for_prefix": ps.request_count == 1,
                }
            else:
                return {"success": False, "error": f"HTTP {resp.status_code}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    print(f"\n{'='*70}")
    print("TESTING ALL THREE OPTIMIZATIONS")
    print(f"{'='*70}")
    print(f"Agents: {num_agents}")
    print(f"Requests per agent: {requests_per_agent}")
    print(f"Accumulation window: {accumulation_ms}ms")
    print(f"Priority scheduling: {'enabled' if enable_priority else 'disabled'}")
    print(f"{'='*70}\n")

    async with httpx.AsyncClient() as client:
        # Check vLLM
        try:
            health = await client.get(f"{VLLM_URL}/health", timeout=30)
            print(f"vLLM status: {health.status_code}")
        except Exception as e:
            print(f"vLLM: {e}")

        # Build all requests
        all_requests = []
        for i in range(num_agents):
            task_name, task_prompt = AGENT_TASKS[i % len(AGENT_TASKS)]
            agent_id = f"agent-{i+1:02d}"
            for req_num in range(requests_per_agent):
                all_requests.append((agent_id, task_name, task_prompt, req_num))

        print(f"Total requests to process: {len(all_requests)}")

        # OPTIMIZATION 1: Batch with accumulation window
        start_time = time.time()
        batches = []
        current_batch = []

        # Sort by priority (Optimization 3) then by prefix (Optimization 2)
        def get_sort_key(req):
            agent_id, task_name, _, req_num = req
            state = get_agent_state(agent_id)
            priority = state.get_priority().value
            # Group same tasks together (same prefix)
            return (priority, task_name, req_num)

        if enable_priority:
            all_requests.sort(key=get_sort_key)

        # Create batches
        for req in all_requests:
            current_batch.append(req)
            if len(current_batch) >= 8:
                batches.append(current_batch)
                current_batch = []
        if current_batch:
            batches.append(current_batch)

        print(f"Created {len(batches)} batches")

        # Process batches
        for batch_idx, batch in enumerate(batches):
            batch_sizes.append(len(batch))
            print(f"  Batch {batch_idx + 1}: {len(batch)} requests", end="")

            # OPTIMIZATION 2: Sort within batch by prefix for cache locality
            batch.sort(key=lambda x: (x[1], x[3]))  # Sort by task_name, then request_num

            # Accumulation window
            if batch_idx > 0:
                await asyncio.sleep(accumulation_ms / 1000)

            # Send batch concurrently
            batch_results = await asyncio.gather(*[
                send_request(client, agent_id, task_name, task_prompt, req_num)
                for agent_id, task_name, task_prompt, req_num in batch
            ])

            all_results.extend(batch_results)
            successful = sum(1 for r in batch_results if r.get("success"))
            print(f" -> {successful}/{len(batch)} successful")

        total_time = time.time() - start_time

    # Calculate metrics
    successful = [r for r in all_results if r.get("success")]

    if not successful:
        return {"error": "No successful requests"}

    # Optimization 1 metrics
    opt1_metrics = {
        "total_batches": len(batch_sizes),
        "avg_batch_size": round(sum(batch_sizes) / len(batch_sizes), 2),
        "batch_sizes": batch_sizes,
    }

    # Optimization 2 metrics - Prefix cache analysis
    opt2_metrics = {
        "unique_prefixes": len(prefix_stats),
        "per_prefix": {},
    }

    total_first = 0
    total_subsequent = 0
    total_first_latency = 0
    total_subsequent_latency = 0

    for ph, ps in prefix_stats.items():
        opt2_metrics["per_prefix"][ph[:8]] = {
            "total_requests": ps.request_count,
            "first_request_latency_ms": round(ps.first_request_latency_ms),
            "avg_subsequent_latency_ms": round(ps.avg_subsequent_latency),
            "cache_speedup": round(ps.cache_speedup, 2),
            "subsequent_count": len(ps.subsequent_latencies_ms),
        }
        total_first += 1
        total_subsequent += len(ps.subsequent_latencies_ms)
        total_first_latency += ps.first_request_latency_ms
        total_subsequent_latency += sum(ps.subsequent_latencies_ms)

    if total_subsequent > 0:
        avg_first = total_first_latency / total_first
        avg_subsequent = total_subsequent_latency / total_subsequent
        opt2_metrics["overall_cache_speedup"] = round(avg_first / avg_subsequent, 2) if avg_subsequent > 0 else 1.0
        opt2_metrics["avg_first_request_ms"] = round(avg_first)
        opt2_metrics["avg_cached_request_ms"] = round(avg_subsequent)
    else:
        opt2_metrics["overall_cache_speedup"] = 1.0

    # Optimization 3 metrics - Priority scheduling
    priority_counts = {}
    for pd in priority_decisions:
        p = pd["priority"]
        priority_counts[p] = priority_counts.get(p, 0) + 1

    opt3_metrics = {
        "enabled": enable_priority,
        "priority_distribution": priority_counts,
        "agents_tracked": len(agent_states),
        "decisions_made": len(priority_decisions),
    }

    # Add per-agent summary
    opt3_metrics["per_agent"] = {}
    for agent_id, state in agent_states.items():
        agent_results = [r for r in successful if r.get("agent_id") == agent_id]
        opt3_metrics["per_agent"][agent_id] = {
            "requests": state.requests_completed,
            "final_priority": state.get_priority().name,
            "avg_latency_ms": round(sum(r["latency_ms"] for r in agent_results) / len(agent_results)) if agent_results else 0,
        }

    # Overall metrics
    latencies = sorted([r["latency_ms"] for r in successful])
    p50_idx = int(len(latencies) * 0.50)
    p95_idx = int(len(latencies) * 0.95)

    return {
        "summary": {
            "total_time_sec": round(total_time, 2),
            "successful_requests": len(successful),
            "failed_requests": len(all_results) - len(successful),
            "total_tokens": sum(r.get("completion_tokens", 0) for r in successful),
            "tokens_per_sec": round(sum(r.get("completion_tokens", 0) for r in successful) / total_time, 2),
            "avg_latency_ms": round(sum(r["latency_ms"] for r in successful) / len(successful)),
            "p50_latency_ms": round(latencies[p50_idx]),
            "p95_latency_ms": round(latencies[min(p95_idx, len(latencies) - 1)]),
        },
        "optimization_1_batching": opt1_metrics,
        "optimization_2_prefix_cache": opt2_metrics,
        "optimization_3_priority": opt3_metrics,
    }


def print_results(results: dict):
    """Print detailed results."""
    s = results.get("summary", {})
    o1 = results.get("optimization_1_batching", {})
    o2 = results.get("optimization_2_prefix_cache", {})
    o3 = results.get("optimization_3_priority", {})

    print(f"""
╔══════════════════════════════════════════════════════════════════════╗
║                    OPTIMIZATION TEST RESULTS                          ║
╠══════════════════════════════════════════════════════════════════════╣
║ SUMMARY                                                               ║
║   Total time:          {s.get('total_time_sec', 0):>8.1f} sec                              ║
║   Successful requests: {s.get('successful_requests', 0):>8}                                   ║
║   Tokens/sec:          {s.get('tokens_per_sec', 0):>8.1f}                                   ║
║   Avg latency:         {s.get('avg_latency_ms', 0):>8} ms                                ║
║   P50 latency:         {s.get('p50_latency_ms', 0):>8} ms                                ║
║   P95 latency:         {s.get('p95_latency_ms', 0):>8} ms                                ║
╠══════════════════════════════════════════════════════════════════════╣
║ OPTIMIZATION 1: Batching                                              ║
║   Total batches:       {o1.get('total_batches', 0):>8}                                   ║
║   Avg batch size:      {o1.get('avg_batch_size', 0):>8.1f}                                   ║
╠══════════════════════════════════════════════════════════════════════╣
║ OPTIMIZATION 2: Prefix Cache                                          ║
║   Unique prefixes:     {o2.get('unique_prefixes', 0):>8}                                   ║
║   First request avg:   {o2.get('avg_first_request_ms', 0):>8} ms                                ║
║   Cached request avg:  {o2.get('avg_cached_request_ms', 0):>8} ms                                ║
║   Cache speedup:       {o2.get('overall_cache_speedup', 1.0):>8.2f}x                                  ║
╠══════════════════════════════════════════════════════════════════════╣
║ OPTIMIZATION 3: Priority Scheduling                                   ║
║   Enabled:             {'Yes' if o3.get('enabled') else 'No':>8}                                   ║
║   Agents tracked:      {o3.get('agents_tracked', 0):>8}                                   ║
║   Priority distribution:                                              ║""")

    for priority, count in sorted(o3.get("priority_distribution", {}).items()):
        print(f"║     {priority:<18} {count:>8} requests                           ║")

    print("""╚══════════════════════════════════════════════════════════════════════╝
""")


@app.local_entrypoint()
def main(num_agents: int = 10, requests_per_agent: int = 3):
    """Run the optimization test."""
    results = run_optimized_test.remote(
        num_agents=num_agents,
        requests_per_agent=requests_per_agent,
        accumulation_ms=250,
        enable_priority=True,
    )

    print_results(results)

    # Save detailed results
    with open("results/optimization_test_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("Detailed results saved to results/optimization_test_results.json")
