# vLLM gRPC Parser Plugin (Deprecated)

> [!WARNING]
> `vllmgrpc-parser` (`vllm.grpc.engine.VllmEngine`) is deprecated in `v1.1.0` and scheduled for removal in `v1.3.0`. Use [`vllminference-parser`](../vllminference/README.md) (`vllm.Inference`) instead.

**Type:** `vllmgrpc-parser`

Parses H2C (HTTP/2 cleartext) requests and responses in the vLLM gRPC API format. Use this parser when the EPP fronts a vLLM instance that serves its gRPC inference API.

Extracts model name, prompt content, and token metadata from the gRPC request binary framing. Supports the vLLM generate and embed gRPC paths.

**Parameters:** None.

## Migration to `vllminference-parser`

The two parsers read different gRPC services, which different vLLM servers provide. The migration changes the engine, the client and the router, not only the parser name.

| | Old | New |
| :--- | :--- | :--- |
| Parser | `vllmgrpc-parser` | `vllminference-parser` |
| gRPC service | `vllm.grpc.engine.VllmEngine` | `vllm.Inference` |
| vLLM server | `vllm serve <model> --grpc --port 50051` serves gRPC in place of HTTP | `VLLM_USE_RUST_FRONTEND=1 vllm serve <model> --port 8000 --grpc-port 50051` serves gRPC next to HTTP |
| Embeddings | `VllmEngine/Embed` | Not over gRPC. `vllm serve <model>` serves `/v1/embeddings` over HTTP. |

Old chart values:

```yaml
router:
  modelServers:
    type: vllm
    protocol: grpc
    targetPorts:
      - number: 50051
  epp:
    parsers:
      - vllmgrpc-parser
      - passthrough-parser
```

New chart values. The chart selects `vllminference-parser` for this pool, and the EPP reads the metrics from the HTTP port:

```yaml
router:
  modelServers:
    type: vllm
    protocol: grpc
    targetPorts:
      - number: 50051
  epp:
    metricsDataSource:
      port: 8000
```

The EPP does not check which of the two services an endpoint provides. While both servers run, give each its own pool.

---

## Related Documentation
- [Parsers Index](../README.md)
