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

The following plugins produce this attribute:

- **`engine-capacity-extractor`** (Data Layer): Parses `--max-num-seqs`, the
  engine's queue cap and the data-parallel flags from the container command
  lines of the pod, and stamps every endpoint of the pod.

  In a pod with several engine containers, each endpoint gets the limits of the
  container that owns its port, by a declared `containerPort` or by `--port`.
  Behind an llm-d sidecar that is the container on `--model-server-port`, and
  with the sidecar's `--data-parallel-size` the port of each rank. A sidecar that
  does not set `--model-server-port` is not recognized. When the pod spec does
  not tell the engine of an endpoint, the attribute carries no limits.

  When only one container of the pod sets a limit, every port of the pod gets its
  limits, also a port that another container declares. There are two exceptions
  without limits: a port whose llm-d sidecar forwards to another port than the
  container's, and the port of another container in a pool that also selects a port
  of the container with the limits.

  A rank endpoint (one per rank of a pod with the `llm-d.ai/data-parallel-size-local`
  annotation) gets `--max-num-seqs`. Any other endpoint gets `--max-num-seqs` times the
  engines its port runs requests on: `--data-parallel-size` with internal load
  balancing, `--data-parallel-size-local` with hybrid load balancing, and one
  with external load balancing (`--data-parallel-rank`,
  `--data-parallel-external-lb`, or `--data-parallel-multi-port-external-lb`).
  Hybrid load balancing without `--data-parallel-size-local` counts one engine.
  As in vLLM, a long flag may spell its name with underscores
  (`--max_num_seqs`).
  The queue cap comes from one of these flags:
  - SGLang's `--max-queued-requests` caps the queue of each rank. The only
    endpoint of a container gets it times `--dp-size` and `--attn-dp-size`. Each of
    several endpoints, one per rank behind a header or on a port of its own,
    gets the value itself. So does a single endpoint of SGLang's Rust server
    (`SGLANG_RUST_SERVER=1` in the container's `env`), where each rank listens
    on a port of its own. With `--disaggregation-mode prefill` or `decode`,
    SGLang ignores the cap and the attribute carries none.
  - vLLM's `--max-num-queued-reqs` counts the waiting and running requests of
    every engine behind the port. The cap is what it leaves when each engine
    runs `--max-num-seqs` requests. Without `--max-num-seqs` it is unknown,
    unless the flag is 0.
  - `llm-d-inference-sim`'s `--max-waiting-queue-length` is used as is.

  A pod whose command lines set neither limit yields no attribute.

## Consumers

The following plugins consume this attribute:

- **`prefix-cache-affinity-filter`** (Scheduling): Sends a request to other endpoints when
  the queues of all endpoints that hold its prefix are nearly full.
- **`concurrency-detector`** (Flow Control): Supplies a limit when neither a matched
  `endpointOverrides` entry nor the pool-level configuration sets it. Logs a warning when
  its limit is above `MaxNumSeqs` plus `MaxQueuedRequests`.
- **`utilization-detector`** (Flow Control): Logs a warning when its queue depth
  limit is above `MaxQueuedRequests`.
