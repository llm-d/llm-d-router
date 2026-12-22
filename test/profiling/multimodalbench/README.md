# Multimodal Payload Benchmark (`ext_proc` vs. Linked `pkg/epp/proxy`)

Hermetic Go benchmark comparing the Coordinator + HTTP gateway + `FULL_DUPLEX_STREAMED` `ext_proc` (62 KB body chunks) topology against the in-process linked `pkg/epp/proxy.RoundTripper` topology (`cmd/router` data path) on `1 MiB`, `16 MiB`, and `64 MiB` multimodal OpenAI `/v1/chat/completions` payloads.

Covers all three `cmd/router` modes:

- `passthrough` (`steps: []`)
- `decode` (`steps: [decode]` with `kv-none`)
- `disagg_pd` (`steps: [prefill, decode]` with `kv-nixl`)

Reports `ns/op`, `ttft-ms/op`, `cpu-ms/op`, `B/op`, `allocs/op`, and `heap-inuse-MiB`.

## Run

Verify parity across all modes and topologies with the race detector:

```sh
go test -race -v ./test/profiling/multimodalbench/
```

Run the full `1 MiB` / `16 MiB` / `64 MiB` benchmark:

```sh
go test -run=^$ -bench=BenchmarkMultimodalRequest -benchmem -benchtime=5x -timeout=15m ./test/profiling/multimodalbench/
```

Run the short smoke variant (`1 MiB` only):

```sh
go test -short -run=^$ -bench=BenchmarkMultimodalRequest -benchmem -benchtime=1x ./test/profiling/multimodalbench/
```
