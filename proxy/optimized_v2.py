"""
Optimized Scheduler v2 - Full implementation of all three optimizations.

Optimization 1: Accumulation Window (batch-aware scheduling)
Optimization 2: Prefix-Aware Grouping with cache metrics
Optimization 3: Priority Scheduling based on agent state
"""
import asyncio
import time
import uuid
import hashlib
import heapq
from dataclasses import dataclass, field
from typing import Optional
from enum import IntEnum
import httpx

from .metrics import MetricsCollector


class AgentPriority(IntEnum):
    """Priority levels for agents (lower = higher priority)."""
    CRITICAL = 0    # Agent is mid-task, has momentum
    HIGH = 1        # Agent recently active
    NORMAL = 2      # Default priority
    LOW = 3         # Agent idle or just starting
    BACKGROUND = 4  # Can wait indefinitely


@dataclass
class AgentState:
    """Track state for each agent."""
    agent_id: str
    requests_completed: int = 0
    last_request_time: float = 0
    current_task_requests: int = 0  # Requests in current "task burst"
    avg_latency_ms: float = 0
    total_tokens: int = 0

    def update(self, latency_ms: float, tokens: int):
        """Update state after a completed request."""
        self.requests_completed += 1
        self.current_task_requests += 1
        self.last_request_time = time.time()
        self.total_tokens += tokens
        # Running average of latency
        self.avg_latency_ms = (
            (self.avg_latency_ms * (self.requests_completed - 1) + latency_ms)
            / self.requests_completed
        )

    def get_priority(self) -> AgentPriority:
        """
        Calculate agent priority based on state.

        Prioritize agents that are:
        - Mid-task (have recent activity and momentum)
        - Have been waiting longer
        """
        now = time.time()
        time_since_last = now - self.last_request_time if self.last_request_time > 0 else float('inf')

        # New agent or very stale - low priority
        if self.requests_completed == 0 or time_since_last > 60:
            return AgentPriority.LOW

        # Agent with momentum (multiple recent requests)
        if self.current_task_requests >= 2 and time_since_last < 10:
            return AgentPriority.CRITICAL

        # Recently active
        if time_since_last < 30:
            return AgentPriority.HIGH

        return AgentPriority.NORMAL


@dataclass(order=True)
class PrioritizedRequest:
    """Request with priority for heap queue."""
    priority: int
    arrival_time: float
    request_id: str = field(compare=False)
    prefix_hash: str = field(compare=False)
    agent_id: str = field(compare=False)
    body: dict = field(compare=False)


@dataclass
class PrefixStats:
    """Track prefix cache statistics."""
    prefix_hash: str
    request_count: int = 0
    total_prompt_tokens: int = 0
    total_prompt_time_ms: float = 0
    estimated_cache_hits: int = 0

    def record_request(self, prompt_tokens: int, prompt_time_ms: float, is_likely_cache_hit: bool):
        """Record a request using this prefix."""
        self.request_count += 1
        self.total_prompt_tokens += prompt_tokens
        self.total_prompt_time_ms += prompt_time_ms
        if is_likely_cache_hit:
            self.estimated_cache_hits += 1

    @property
    def cache_hit_rate(self) -> float:
        if self.request_count <= 1:
            return 0.0
        # First request can't be a cache hit
        return self.estimated_cache_hits / (self.request_count - 1) if self.request_count > 1 else 0.0

    @property
    def avg_prompt_time_ms(self) -> float:
        return self.total_prompt_time_ms / self.request_count if self.request_count > 0 else 0.0


class OptimizedSchedulerV2:
    """
    Full optimized scheduler with all three optimizations.

    Optimization 1 - Accumulation Window:
        Buffer requests for N ms to build larger batches.

    Optimization 2 - Prefix-Aware Grouping:
        Group requests by prefix hash and track cache hit rates.
        Same-prefix requests are batched together for better KV cache reuse.

    Optimization 3 - Priority Scheduling:
        Track agent state and prioritize "hot" agents over idle ones.
        Agents mid-task get higher priority than agents just starting.
    """

    def __init__(
        self,
        vllm_client: httpx.AsyncClient,
        metrics: MetricsCollector,
        accumulation_window_ms: int = 250,
        max_batch_size: int = 16,
        enable_priority: bool = True,
    ):
        self.client = vllm_client
        self.metrics = metrics

        # Optimization 1: Batching config
        self.accumulation_window_ms = accumulation_window_ms
        self.max_batch_size = max_batch_size

        # Optimization 2: Prefix tracking
        self.prefix_stats: dict[str, PrefixStats] = {}
        self.prefix_first_request_time: dict[str, float] = {}

        # Optimization 3: Priority scheduling
        self.enable_priority = enable_priority
        self.agent_states: dict[str, AgentState] = {}

        # Request handling
        self.priority_queue: list[PrioritizedRequest] = []
        self.pending: dict[str, asyncio.Future] = {}
        self._task: Optional[asyncio.Task] = None
        self._queue_lock = asyncio.Lock()

    async def start(self):
        """Start the dispatch loop."""
        self._task = asyncio.create_task(self._dispatch_loop())

    async def stop(self):
        """Stop the dispatch loop."""
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    def get_or_create_agent_state(self, agent_id: str) -> AgentState:
        """Get or create agent state tracker."""
        if agent_id not in self.agent_states:
            self.agent_states[agent_id] = AgentState(agent_id=agent_id)
        return self.agent_states[agent_id]

    async def submit(
        self,
        request_id: str,
        prefix_hash: str,
        body: dict,
        agent_id: str = "default",
    ) -> dict:
        """Submit a request with priority scheduling."""
        loop = asyncio.get_event_loop()
        future = loop.create_future()
        self.pending[request_id] = future

        # Get agent priority
        agent_state = self.get_or_create_agent_state(agent_id)
        priority = agent_state.get_priority() if self.enable_priority else AgentPriority.NORMAL

        # Create prioritized request
        req = PrioritizedRequest(
            priority=priority.value,
            arrival_time=time.time(),
            request_id=request_id,
            prefix_hash=prefix_hash,
            agent_id=agent_id,
            body=body,
        )

        # Add to priority queue
        async with self._queue_lock:
            heapq.heappush(self.priority_queue, req)

        # Track prefix
        if prefix_hash not in self.prefix_stats:
            self.prefix_stats[prefix_hash] = PrefixStats(prefix_hash=prefix_hash)

        return await future

    async def _dispatch_loop(self):
        """Main dispatch loop with all optimizations."""
        while True:
            batch: list[PrioritizedRequest] = []

            # Wait for first request
            while not self.priority_queue:
                await asyncio.sleep(0.01)

            async with self._queue_lock:
                if self.priority_queue:
                    batch.append(heapq.heappop(self.priority_queue))

            # Optimization 1: Accumulation window
            deadline = time.time() + (self.accumulation_window_ms / 1000)

            while time.time() < deadline and len(batch) < self.max_batch_size:
                try:
                    await asyncio.sleep(0.01)
                    async with self._queue_lock:
                        if self.priority_queue:
                            batch.append(heapq.heappop(self.priority_queue))
                except asyncio.TimeoutError:
                    break

            if not batch:
                continue

            # Optimization 2: Sort by prefix hash for cache locality
            # Requests with same prefix should be adjacent
            batch.sort(key=lambda x: (x.prefix_hash, x.priority, x.arrival_time))

            # Generate batch ID
            batch_id = f"batch-{uuid.uuid4().hex[:8]}"

            # Record batch metrics
            self.metrics.record_batch(size=len(batch), batch_id=batch_id)

            dispatch_time = time.time()

            # Record dispatch for all requests
            for req in batch:
                self.metrics.record_request_dispatched(req.request_id, dispatch_time, batch_id)

            # Group by prefix for better cache utilization
            prefix_groups: dict[str, list[PrioritizedRequest]] = {}
            for req in batch:
                if req.prefix_hash not in prefix_groups:
                    prefix_groups[req.prefix_hash] = []
                prefix_groups[req.prefix_hash].append(req)

            # Dispatch each prefix group together
            # This maximizes prefix cache hits within vLLM
            tasks = []
            for prefix_hash, group in prefix_groups.items():
                is_first_for_prefix = prefix_hash not in self.prefix_first_request_time
                if is_first_for_prefix:
                    self.prefix_first_request_time[prefix_hash] = time.time()

                for i, req in enumerate(group):
                    # First request in group populates cache, rest should hit
                    is_cache_hit_candidate = i > 0 or not is_first_for_prefix
                    tasks.append(self._execute(req, batch_id, is_cache_hit_candidate))

            await asyncio.gather(*tasks, return_exceptions=True)

    async def _execute(
        self,
        req: PrioritizedRequest,
        batch_id: str,
        is_cache_hit_candidate: bool,
    ):
        """Execute a single request and track metrics."""
        start_time = time.time()

        try:
            response = await self.client.post(
                "/v1/chat/completions",
                json=req.body,
                timeout=120.0,
            )
            response.raise_for_status()
            result = response.json()

            end_time = time.time()
            latency_ms = (end_time - start_time) * 1000

            # Extract usage
            usage = result.get("usage", {})
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)

            # Estimate if this was a cache hit based on prompt processing time
            # Cache hits process prompts much faster
            # Rough heuristic: < 5ms per 100 tokens suggests cache hit
            tokens_per_ms = prompt_tokens / latency_ms if latency_ms > 0 else 0
            is_likely_cache_hit = is_cache_hit_candidate and tokens_per_ms > 20

            # Update prefix stats (Optimization 2)
            if req.prefix_hash in self.prefix_stats:
                self.prefix_stats[req.prefix_hash].record_request(
                    prompt_tokens=prompt_tokens,
                    prompt_time_ms=latency_ms,  # Approximate
                    is_likely_cache_hit=is_likely_cache_hit,
                )

            # Update agent state (Optimization 3)
            agent_state = self.get_or_create_agent_state(req.agent_id)
            agent_state.update(latency_ms=latency_ms, tokens=completion_tokens)

            # Resolve future
            if req.request_id in self.pending:
                self.pending[req.request_id].set_result(result)

        except Exception as e:
            if req.request_id in self.pending:
                self.pending[req.request_id].set_exception(e)

        finally:
            self.pending.pop(req.request_id, None)

    def get_prefix_cache_stats(self) -> dict:
        """Get prefix cache statistics."""
        stats = {}
        for prefix_hash, ps in self.prefix_stats.items():
            stats[prefix_hash] = {
                "request_count": ps.request_count,
                "estimated_cache_hits": ps.estimated_cache_hits,
                "cache_hit_rate": round(ps.cache_hit_rate * 100, 1),
                "avg_prompt_time_ms": round(ps.avg_prompt_time_ms, 2),
            }
        return stats

    def get_agent_priority_stats(self) -> dict:
        """Get agent priority statistics."""
        stats = {}
        for agent_id, state in self.agent_states.items():
            stats[agent_id] = {
                "requests_completed": state.requests_completed,
                "current_priority": state.get_priority().name,
                "avg_latency_ms": round(state.avg_latency_ms, 2),
                "total_tokens": state.total_tokens,
            }
        return stats

    def get_optimization_summary(self) -> dict:
        """Get summary of all optimization metrics."""
        prefix_stats = self.get_prefix_cache_stats()
        agent_stats = self.get_agent_priority_stats()

        # Aggregate prefix cache stats
        total_requests = sum(ps["request_count"] for ps in prefix_stats.values())
        total_cache_hits = sum(ps["estimated_cache_hits"] for ps in prefix_stats.values())
        overall_cache_rate = (total_cache_hits / (total_requests - len(prefix_stats))) * 100 if total_requests > len(prefix_stats) else 0

        # Aggregate priority stats
        priority_distribution = {}
        for state in self.agent_states.values():
            priority = state.get_priority().name
            priority_distribution[priority] = priority_distribution.get(priority, 0) + 1

        return {
            "optimization_1_batching": {
                "accumulation_window_ms": self.accumulation_window_ms,
                "max_batch_size": self.max_batch_size,
            },
            "optimization_2_prefix_cache": {
                "unique_prefixes": len(prefix_stats),
                "total_requests": total_requests,
                "estimated_cache_hits": total_cache_hits,
                "overall_cache_hit_rate_pct": round(overall_cache_rate, 1),
                "per_prefix": prefix_stats,
            },
            "optimization_3_priority": {
                "enabled": self.enable_priority,
                "active_agents": len(agent_stats),
                "priority_distribution": priority_distribution,
                "per_agent": agent_stats,
            },
        }
