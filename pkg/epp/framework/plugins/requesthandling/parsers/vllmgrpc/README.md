# vLLM gRPC Parser Plugin (Deprecated)

> [!WARNING]
> `vllmgrpc-parser` (`vllm.grpc.engine.VllmEngine`) is deprecated in `v1.1.0` and scheduled for removal in `v1.3.0`. Use [`vllminference-parser`](../vllminference/README.md) (`vllm.Inference`) instead.

**Type:** `vllmgrpc-parser`

Parses H2C (HTTP/2 cleartext) requests and responses in the vLLM gRPC API format. Use this parser when the EPP fronts a vLLM instance that serves its gRPC inference API.

Extracts model name, prompt content, and token metadata from the gRPC request binary framing. Supports the vLLM generate and embed gRPC paths.

**Parameters:** None.

---

## Related Documentation
- [Parsers Index](../README.md)
