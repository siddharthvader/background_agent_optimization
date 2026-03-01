"""Metrics collection for the inference proxy."""
import time
import json
import threading
from dataclasses import dataclass, field, asdict
from typing import Optional
from pathlib import Path


@dataclass
class RequestLog:
    """Log entry for a single request."""
    request_id: str
    prefix_hash: str
    arrived_at: float
    dispatched_at: Optional[float] = None
    completed_at: Optional[float] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    queue_wait_ms: float = 0
    llm_latency_ms: float = 0
    batch_id: Optional[str] = None


class MetricsCollector:
    """Collect and aggregate metrics from the proxy."""

    def __init__(self):
        self.requests: dict[str, RequestLog] = {}
        self.batch_sizes: list[int] = []
        self.start_time = time.time()
        self._lock = threading.Lock()

    def record_request_arrival(
        self,
        request_id: str,
        prefix_hash: str,
        message_count: int,
        timestamp: float,
    ):
        """Record when a request arrives at the proxy."""
        with self._lock:
            self.requests[request_id] = RequestLog(
                request_id=request_id,
                prefix_hash=prefix_hash,
                arrived_at=timestamp,
            )

    def record_request_dispatched(self, request_id: str, timestamp: float, batch_id: str = None):
        """Record when a request is dispatched to vLLM."""
        with self._lock:
            if request_id in self.requests:
                req = self.requests[request_id]
                req.dispatched_at = timestamp
                req.queue_wait_ms = (timestamp - req.arrived_at) * 1000
                req.batch_id = batch_id

    def record_batch(self, size: int, batch_id: str = None):
        """Record a batch dispatch."""
        with self._lock:
            self.batch_sizes.append(size)

    def record_request_complete(
        self,
        request_id: str,
        response: dict,
        timestamp: float,
    ):
        """Record when a request completes."""
        with self._lock:
            if request_id in self.requests:
                req = self.requests[request_id]
                req.completed_at = timestamp

                dispatched_at = req.dispatched_at or req.arrived_at
                req.llm_latency_ms = (timestamp - dispatched_at) * 1000

                usage = response.get("usage", {})
                req.prompt_tokens = usage.get("prompt_tokens", 0)
                req.completion_tokens = usage.get("completion_tokens", 0)
                req.total_tokens = usage.get("total_tokens", 0)

    def snapshot_dict(self) -> dict:
        """Get a snapshot of current metrics."""
        with self._lock:
            completed = [r for r in self.requests.values() if r.completed_at]
            elapsed = time.time() - self.start_time

            total_prompt_tokens = sum(r.prompt_tokens for r in completed)
            total_completion_tokens = sum(r.completion_tokens for r in completed)

            avg_latency = (
                sum(r.llm_latency_ms for r in completed) / len(completed)
                if completed else 0
            )
            avg_queue_wait = (
                sum(r.queue_wait_ms for r in completed) / len(completed)
                if completed else 0
            )
            avg_batch = (
                sum(self.batch_sizes) / len(self.batch_sizes)
                if self.batch_sizes else 0
            )

            # P95 latency
            if completed:
                latencies = sorted([r.llm_latency_ms for r in completed])
                p95_idx = int(len(latencies) * 0.95)
                p95_latency = latencies[min(p95_idx, len(latencies) - 1)]
            else:
                p95_latency = 0

            # Group by prefix_hash
            prefix_counts: dict[str, int] = {}
            for r in completed:
                prefix_counts[r.prefix_hash] = prefix_counts.get(r.prefix_hash, 0) + 1

            return {
                "elapsed_sec": round(elapsed, 2),
                "total_requests": len(self.requests),
                "completed_requests": len(completed),
                "in_flight": len(self.requests) - len(completed),
                "total_prompt_tokens": total_prompt_tokens,
                "total_completion_tokens": total_completion_tokens,
                "total_tokens": total_prompt_tokens + total_completion_tokens,
                "tokens_per_sec": round(total_completion_tokens / elapsed, 2) if elapsed > 0 else 0,
                "avg_latency_ms": round(avg_latency, 2),
                "p95_latency_ms": round(p95_latency, 2),
                "avg_queue_wait_ms": round(avg_queue_wait, 2),
                "avg_batch_size": round(avg_batch, 2),
                "batch_count": len(self.batch_sizes),
                "batch_sizes": self.batch_sizes[-50:],  # Last 50
                "unique_prefixes": len(prefix_counts),
                "prefix_distribution": prefix_counts,
            }

    def save_to_file(self, path: str):
        """Save full metrics to a JSON file."""
        with self._lock:
            data = {
                "summary": self.snapshot_dict(),
                "requests": [
                    {
                        "request_id": r.request_id,
                        "prefix_hash": r.prefix_hash,
                        "arrived_at": r.arrived_at,
                        "dispatched_at": r.dispatched_at,
                        "completed_at": r.completed_at,
                        "prompt_tokens": r.prompt_tokens,
                        "completion_tokens": r.completion_tokens,
                        "queue_wait_ms": r.queue_wait_ms,
                        "llm_latency_ms": r.llm_latency_ms,
                        "batch_id": r.batch_id,
                    }
                    for r in self.requests.values()
                ],
                "batch_sizes": self.batch_sizes,
            }
        Path(path).write_text(json.dumps(data, indent=2))

    def reset(self):
        """Reset all metrics."""
        with self._lock:
            self.requests.clear()
            self.batch_sizes.clear()
            self.start_time = time.time()
