# Multimodal Payload Benchmark (`ext_proc` vs. Linked `pkg/epp/proxy`)

Hermetic Go benchmark on `1 MiB`, `16 MiB`, and `64 MiB` multimodal OpenAI `/v1/chat/completions` payloads (one inline base64 `image_url`). It compares two topologies:

- `ext_proc`: the Coordinator, a fake Go HTTP gateway in place of Envoy, and the EPP ext_proc server started as `cmd/epp` starts it (TLS with a self-signed certificate). The gateway sends the request body in `FULL_DUPLEX_STREAMED` chunks of 32 KiB, the buffer limit of the standalone chart's Envoy listener, and dials the EPP with the HTTP/2 windows of the chart's `ext_proc` cluster (64 KiB stream, 1 MiB connection).
- `linked`: the Coordinator calling the EPP in process through `pkg/epp/proxy.RoundTripper`, the `cmd/router` data path.

It covers three pipelines, none with a `render` or `encode` step:

- `passthrough` (`steps: []`)
- `decode` (`steps: [decode]` with `kv-none`)
- `disagg_pd` (`steps: [prefill, decode]` with `kv-nixl`)

The tokenize-once `[render, decode]` pipeline of `cmd/router` (#5098) is not covered. Its `render` call also carries the full body.

Reports `ns/op`, `ttft-ms/op`, `cpu-ms/op`, `B/op`, `allocs/op`, and `live-heap-MiB`.

- `B/op`, `allocs/op`, and `live-heap-MiB` of `ext_proc` include the fake gateway, which also buffers the whole mutated body before it calls the worker. Envoy does not allocate on the Go heap, so these overstate the Go memory of a real Envoy deployment. Compare them with `linked` only with this in mind.
- `cpu-ms/op` is the CPU time of the whole test process, including the fake gateway and the mock worker. It is only reported on Unix, from `getrusage`.
- `live-heap-MiB` is the live heap above the idle baseline while the mock worker holds one more, untimed request: the worker runs a GC and reads the heap after it reads each request body and before it answers. For `disagg_pd` it is the larger of the prefill and decode samples.

## Streamed chat

`BenchmarkStreamedChatRequest` runs the `passthrough` and `decode` pipelines on 4 KiB chat requests, 16 at a time. The mock worker streams 128 content chunks per response, 2 ms apart, and flushes each one, so `ext_proc` carries every chunk to the EPP and back. `disagg_pd` is not covered here: its prefill phase returns a non-streamed JSON response, and the streamed comparison isolates `ext_proc`-vs-linked overhead on the decode SSE path, which `passthrough` and `decode` already exercise.

It reports `ttft-p50-ms`, `ttft-p99-ms`, `cpu-ms/op`, `B/op`, and `allocs/op` per request. `ns/op` is the wall time divided by the number of requests, and the chunk interval dominates it. `cpu-ms/op` includes the client and mock worker in both topologies, and it also includes the fake Go gateway in `ext_proc`. `B/op` and `allocs/op` of `ext_proc` likewise include the fake gateway and overstate the Go memory of a real Envoy deployment.

## Run

Run the full `1 MiB` / `16 MiB` / `64 MiB` benchmark in the builder container:

```sh
make bench-multimodal
```

Or on the host:

```sh
go test -run='^$' -bench=BenchmarkMultimodalRequest -benchmem -benchtime=5x -timeout=15m ./test/profiling/multimodalbench/
```

Run the streamed chat benchmark on the host:

```sh
go test -run='^$' -bench=BenchmarkStreamedChatRequest -benchmem -benchtime=1000x ./test/profiling/multimodalbench/
```

`make bench-smoke` runs the `1 MiB` and streamed chat cases once with `-race -short`, then runs the tests of this package with the same flags.

Verify request delivery across all modes and topologies with the race detector:

```sh
go test -race -v ./test/profiling/multimodalbench/
```

`cpu-ms/op` is process CPU time from `getrusage` and is only reported on Unix.

## Routing capture

`TestRoutingCapture` compares routing instead of speed. For each topology it builds an engine from the same EPP config, with five mock workers, and sends 60 chat and completions requests through `[render, prefill, decode]`, one at a time. It writes a [scheduling capture](../../../docs/scheduling_capture.md) of both runs, the request list and the EPP config. The test is skipped unless `CAPTURE_DIR` is set:

```sh
CAPTURE_DIR=/tmp/capture go test -run TestRoutingCapture ./test/profiling/multimodalbench/
go run ./tools/doctor compare /tmp/capture/ext_proc.ndjson /tmp/capture/linked.ndjson
```

`doctor compare` fails when the prompt blocks, the candidates, the picked endpoint or the predicted cached tokens of a decision differ. The pickers break ties at random, so the config gives every pod a score of its own.
