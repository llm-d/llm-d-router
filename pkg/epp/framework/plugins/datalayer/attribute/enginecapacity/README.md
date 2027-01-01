# EngineCapacity Attributes

This package defines the data structure for the request limits a serving engine
runs with, used by capacity-aware flow control plugins.

## `EngineCapacity`

Carries the engine-derived capacity of an endpoint. Parsed once per pod from
the serving container's command line.

- **Key**: `EngineCapacityAttributeKey` (`EngineCapacity`)
- **Fields**:
  - `MaxNumSeqs`: The engine's `--max-num-seqs`, the maximum number of
    sequences one data-parallel engine runs concurrently, times the engines
    behind the endpoint's port when the endpoint carries every rank of that
    port, and at most vLLM's `--max-num-queued-reqs`, which counts the running
    requests too. A cap of 0 makes it 0, because vLLM then rejects every
    request. Nil when the engine's command line does not set `--max-num-seqs`.
  - `MaxQueuedRequests`: The requests that can wait on the endpoint before its
    engine rejects the next one. Nil when the engine's command line does not
    set a queue cap.

## Producers

`engine-capacity-extractor` is the only producer of `EngineCapacity`. Each
consumer reads one producer by name, so limits from a second producer would not
merge with these.

- **`engine-capacity-extractor`** (Data Layer): Resolves each field per Pod in
  this precedence order:
  1. Explicit Pod annotation (`llm-d.ai/max-num-seqs`,
     `llm-d.ai/max-queued-requests`).
  2. Engine-reported runtime limit (e.g., `/server_info`; not yet implemented).
  3. Serving container command line, dispatched by the `llm-d.ai/engine-type`
     label (configurable via `engineLabelKey`).

  **Pod annotations** (highest precedence, merged per field; non-negative
  integers):
  - `llm-d.ai/max-num-seqs`: Overrides `MaxNumSeqs` directly on each endpoint
    of the pod (for `--config` files, env vars, wrapper scripts, or engines
    without CLI capacity flags).
  - `llm-d.ai/max-queued-requests`: Overrides `MaxQueuedRequests` directly on
    each endpoint of the pod.

  **Engine command-line rules** (when `llm-d.ai/engine-type` is set):
  - **`vllm` / `vllm-omni`**: Parses `--max-num-seqs`, data-parallel flags, and
    `--max-num-queued-reqs`. A rank endpoint (one per rank of a pod with
    `llm-d.ai/data-parallel-size-local`) gets `--max-num-seqs`. Any other
    endpoint gets `--max-num-seqs` times the engines its port runs requests on:
    `--data-parallel-size` with internal load balancing,
    `--data-parallel-size-local` with hybrid load balancing, and one with
    external load balancing (`--data-parallel-rank`,
    `--data-parallel-external-lb`, or
    `--data-parallel-multi-port-external-lb`). Hybrid load balancing without
    `--data-parallel-size-local` counts one engine. `--max-num-queued-reqs`
    counts waiting and running requests of every engine behind the port; the
    waiting queue cap is what remains after `--max-num-seqs` (or 0 when the
    flag is 0).
  - **`sglang`**: Parses `--max-running-requests` and `--max-queued-requests`.
    With attention data parallelism (`--attn-dp-size > 1`, or
    `--enable-dp-attention` with `--dp-size`), `--max-running-requests` is
    divided across the attention-DP ranks for each rank's limit; a single
    pod-level endpoint scales by total ranks (`--dp-size` × `--attn-dp-size`).
    `--max-queued-requests` caps the queue of each rank (scaled by total ranks
    for a single pod-level endpoint) and is ignored with
    `--disaggregation-mode prefill` or `decode`.
  - **`trtllm-serve`**: Parses `--max-batch-size` as `MaxNumSeqs`. Queue cap is
    omitted unless set via `llm-d.ai/max-queued-requests`.
  - **`triton-tensorrt-llm`, `triton`, `atom`, `tokenspeed`**: These engines do
    not expose request or queue limits as CLI flags (for example, Triton reads
    `config.pbtxt`). No CLI limits are parsed; operators can set
    `llm-d.ai/max-num-seqs` and `llm-d.ai/max-queued-requests` Pod annotations.
  - **Unlabeled pods**: Falls back across vLLM, SGLang, `trtllm-serve`, and
    `llm-d-inference-sim` (`--max-waiting-queue-length`) flags.

  As in vLLM, long flags may spell names with underscores
  (`--max_num_seqs`, `--max_running_requests`, `--max_batch_size`).
  A pod with neither matching CLI flags nor valid annotations yields no
  attribute.

## Consumers

The following plugins consume this attribute:

- **`prefix-cache-affinity-filter`** (Scheduling): Sends a request to other endpoints when
  the queues of all endpoints that hold its prefix are nearly full.
- **`concurrency-detector`** (Flow Control): Supplies a limit when neither a matched
  `endpointOverrides` entry nor the pool-level configuration sets it. Logs a warning when
  its limit is above `MaxNumSeqs` plus `MaxQueuedRequests`.
- **`utilization-detector`** (Flow Control): Logs a warning when its queue depth
  limit is above `MaxQueuedRequests`.
