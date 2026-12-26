# Loopback Hop Benchmark

Hermetic Go benchmark of the `server.loopback` hop, for the budget in [tokenize-once-at-ingress.md](../../../docs/tokenize-once-at-ingress.md): less than 0.5 ms per request and less than 50 us per token chunk. It needs no GPU, no image, and no model.

One Coordinator runs with `server.loopback` and a `[decode]` pipeline. The benchmark sends the same token request to one mock gRPC worker over two paths:

- `direct`: the client sends `vllm.Inference/GenerateStream` to the public listener of the Coordinator.
- `loopback`: the client sends a chat request. The Coordinator forwards it to a mock frontend, which sends the token request to the callback listener and writes one SSE event per chunk.

The callback runs the same handler and pipeline as the direct request. The difference between the two paths is the hop: the forwarded text request, two more TCP connections on `127.0.0.1`, and the mock frontend. The mock frontend runs no chat template, tokenizer, or output parser, so the time of a real frontend comes on top.

The worker streams 32 chunks per response, 20 ms apart, and stamps each one with the time it writes it. All parts run in one process and share its clock.

| Metric | Meaning |
|---|---|
| `request-us` | Median time from the client send until the worker writes the first chunk. |
| `chunk-us`, `chunk-p99-us` | Median and 99th percentile of the time from the worker write until the client has the chunk. |
| `added-request-us`, `added-chunk-us` | Median of `loopback` minus median of `direct`. Compare these with the budget. |
| `cpu-us/chunk` | CPU time of the whole process, including the client, the mock frontend, and the mock worker, divided by the number of chunks. Only reported on Unix, from `getrusage`. |
| `B/op`, `allocs/op` | Go allocations of one round, which is one request on each stream. |

`ns/op` is the time of one round. The chunk interval dominates it.

## Run

In the builder container:

```sh
make bench-loopback
```

On the host:

```sh
go test -run='^$' -bench=BenchmarkLoopbackHop -benchmem -benchtime=50x ./test/profiling/loopbackbench/
```

Each chunk wakes several idle goroutines, so the latencies depend on the machine more than the code does. Compare runs of one machine only.

`make bench-smoke` runs the first case once with `-race -short`, then the test that checks both paths.
