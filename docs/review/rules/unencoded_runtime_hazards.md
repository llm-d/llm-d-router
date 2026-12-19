# Unencoded runtime hazards

## Unjoined timed-out DataProducer goroutines and buffer lifetimes
When writing `DataProducer` plugins around `dataProducerPluginsWithTimeout`: timeout does not join the producer, so check `ctx.Err()` before writes, replace structs instead of mutating shared `*InferenceRequestBody` or `TokenizedRequest` slices in place, and never recycle aliased `sync.Pool` buffers.
- Open: Whether to recover plugin panics per request or terminate the process.

## Envoy ext_proc early header-skip metrics and decode-pod filtering
When changing Envoy `ext_proc` handlers or `SkipResponseProcessing`: record latency and one outcome on early-skip exits, restrict disaggregated fallbacks to decode pods, keep `SkipResponseProcessing: false` when hooks track in-flight load, echo unmodified bodies under `FULL_DUPLEX_STREAMED`, and return typed `errcommon.Error`.

## SSE chunk boundaries, usage folding, and ResponseWriter Unwrap
When parsing streams, folding usage, or wrapping `http.ResponseWriter`: `ext_proc` splits SSE at any byte and coalesces frames, so carry partial lines capping every line, keep `ParseResponse` stateless (never key by `context.Context`), merge non-zero usage without zeros overwriting counts, and implement `Unwrap()` for `http.Flusher`.

## Multi-worker DP endpoint keys by host, port, and rank
When keying per-endpoint maps, prefix indexes, ZMQ sockets, allowlists, or DP routing: key by `(host, port, rank)` (ranks share a pod IP), and omit fallbacks under `x-data-parallel-rank`.

## Bounded metric labels and series cleanup
When adding Prometheus `*Vec` labels or buckets: wrap caller-controlled values (`model_name`, `fairness_id`) in `BoundedLabel` everywhere, `Pin` known constants at init, skip `GaugeVec` writes on overflow, avoid per-pod `GaugeVec` labels, delete removed series, and cap buckets.

## No locks held across network calls
When holding a scheduling-path mutex (including TTL-expiry callbacks) or writing `EndpointExtractor.Extract`: never run synchronous Redis, HTTP, gRPC, or polymorphic `kvblock.Index` network I/O (`Extract` runs under the datastore lock); copy state or run async with a bounded or plugin context.
