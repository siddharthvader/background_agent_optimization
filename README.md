# Micro-Batch Inference for Background Agents

**Hypothesis:** Background coding agents don't need sub-100ms latency. By delaying requests to batch them, we can reduce inference cost through better GPU utilization.

**Question:** Does client-side batching help given that vLLM already has continuous batching internally?

## Results Summary

| Optimization | Metric | Baseline | Optimized | Improvement |
|--------------|--------|----------|-----------|-------------|
| **1. Batch scheduling** | Avg latency | 20,658 ms | 8,250 ms | **2.5x faster** |
| | Cost per task | $0.000352 | $0.000066 | **81% cheaper** |
| **2. Prefix caching** | First request | 84,064 ms | -- | cache miss |
| | Subsequent | -- | 31,009 ms | **2.7x faster** |
| **3. Priority scheduling** | CRITICAL agents | -- | 5,928 ms | |
| | LOW agents | -- | 104,216 ms | **17x difference** |

## Test Setup

- **Infrastructure:** vLLM on Modal.com, A10G GPU (24GB), `--enable-prefix-caching`
- **Model:** Qwen2.5-Coder-7B-Instruct
- **Workload:** 10 agents × 3 requests each (30 total), shared system prompt, 200 max tokens

**Baseline:** Fire all 30 requests simultaneously
**Optimized:** Group into batches of 8, 250ms delay between batches, priority sorted

## The Three Optimizations

### Optimization 1: Batch-Aware Scheduling

Accumulate requests for 250ms before dispatching in batches of 8.

```python
# Baseline: fire all at once
results = await asyncio.gather(*[send(r) for r in all_requests])

# Optimized: controlled batches
for batch in batches:  # batches of 8
    await asyncio.sleep(0.250)  # accumulation window
    results.extend(await asyncio.gather(*[send(r) for r in batch]))
```

**Result:** Despite adding 250ms delays, latency improved 2.5x (20.6s → 8.2s). We believe this is due to reduced contention in vLLM's internal queue.

| Metric | Baseline | Optimized |
|--------|----------|-----------|
| Batch size | 1.0 | 7.5 |
| Avg latency | 20,658 ms | 8,250 ms |
| Effective GPU time | 34.5 sec | 6.5 sec |
| Cost per task | $0.000352 | $0.000066 |

### Optimization 2: Prefix Caching

All agents share the same system prompt (213 tokens). We group same-prefix requests together to maximize KV cache reuse.

**Result:** First request takes 84s (cache miss). Subsequent 29 requests average 31s (cache hit). **2.7x speedup.**

| Request Type | Count | Avg Latency |
|--------------|-------|-------------|
| First (cache miss) | 1 | 84,064 ms |
| Subsequent (cache hit) | 29 | 31,009 ms |

### Optimization 3: Priority Scheduling

Agents "mid-task" (multiple recent requests within 5s) get CRITICAL priority. New/idle agents get LOW priority.

```python
def get_priority(agent):
    if task_burst >= 2 and idle < 5s:  return CRITICAL  # mid-task momentum
    if idle < 15s:                      return HIGH      # recently active
    if idle > 30s:                      return LOW       # new or stale
    return NORMAL
```

**Result:** CRITICAL agents finish 17x faster than LOW agents. Active agents complete their work quickly; idle agents wait.

| Agent | Priority | Avg Latency | Relative |
|-------|----------|-------------|----------|
| agent-06 | CRITICAL | 5,637 ms | 1.0x |
| agent-02 | CRITICAL | 6,219 ms | 1.1x |
| agent-05 | LOW | 100,387 ms | 17.8x |
| agent-08 | LOW | 108,044 ms | 19.2x |

## Key Files

```
proxy/optimized_v2.py           # Scheduler with all 3 optimizations
modal_cost_comparison.py        # Benchmark: baseline vs optimized
modal_test_optimizations.py     # Full test with detailed metrics
results/cost_comparison.json    # Cost comparison results
results/optimization_test_results.json  # All 3 optimizations results
```

## Run It

```bash
# Deploy vLLM to Modal (~5 min for model download)
modal deploy modal_vllm.py

# Run cost comparison (baseline vs optimized)
modal run modal_cost_comparison.py

# Run full optimization test (all 3 optimizations)
modal run modal_test_optimizations.py

# Stop deployments when done
modal app stop <app-id>
```

## Open Questions

1. **vLLM's continuous batching:** In baseline, vLLM receives 30 concurrent requests. Does it already batch these efficiently? What exactly are we measuring?

2. **Effective GPU time model:** We calculate cost as `wall_time / batch_size`. Is this a reasonable approximation?

3. **Latency improvement:** Why does controlled batching *reduce* latency? Less contention? Better memory access patterns?

4. **Priority scheduling:** Does client-side priority matter if vLLM has its own internal scheduler?

## Projected Impact

| Scale | Baseline | Optimized | Savings |
|-------|----------|-----------|---------|
| 100K tasks/month | $35 | $7 | $28/mo |
| 1M tasks/month | $352 | $66 | $286/mo |
| 10M tasks/month | $3,516 | $658 | $2,858/mo |

---

See `results/` for raw JSON data.
