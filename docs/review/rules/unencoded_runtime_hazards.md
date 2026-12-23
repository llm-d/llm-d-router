# Unencoded runtime hazards

## Unjoined timed-out DataProducer goroutines and buffer lifetimes
When writing `DataProducer` plugins around `dataProducerPluginsWithTimeout` or pooling per-request state: timeout does not join the producer, so check `ctx.Err()` before writes, replace structs instead of mutating shared `*InferenceRequestBody` or `TokenizedRequest` slices in place, and never recycle aliased `sync.Pool` buffers. Plugins and policies must not retain response header maps or `ReqMetadata` after the hook returns; the proxy reuses them. Never pool anything reachable from `InferenceRequest` (including `Headers`): flow-control queue items, the evictor, and plugins keep it after the proxy releases the session.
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
When a mutex guards scheduling-path state (including TTL-expiry callbacks): never hold it across Redis, HTTP, gRPC, or polymorphic calls (`kvblock.Index`) doing network I/O; copy state under the lock and call after release with a bounded context.
