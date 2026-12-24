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

## Run

Run the full `1 MiB` / `16 MiB` / `64 MiB` benchmark in the builder container:

```sh
make bench-multimodal
```

Or on the host:

```sh
go test -run='^$' -bench=BenchmarkMultimodalRequest -benchmem -benchtime=5x -timeout=15m ./test/profiling/multimodalbench/
```

`make bench-smoke` runs the `1 MiB` cases once with `-race -short`.

Verify request delivery across all modes and topologies with the race detector:

```sh
go test -race -v ./test/profiling/multimodalbench/
```

`cpu-ms/op` is process CPU time from `getrusage` and is only reported on Unix.
