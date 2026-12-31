# Passthrough Parser Plugin

**Type:** `passthrough-parser`

A model-agnostic parser that passes requests through without interpreting the payload. Use this parser when the request format is not supported by any of the other parsers.

**Limitation:** Because the EPP cannot parse the request payload, scheduling plugins that depend on prompt content (e.g., `prefix-cache-scorer`, `precise-prefix-cache-producer`) will not function. Only load-based and metric-based schedulers are effective with this parser.

**gRPC methods:** A model server serves admin RPCs on its generation port, such as `vllm.Control/Shutdown` and `sglang.api.v1.SglangService/Abort`. The EPP therefore sends a gRPC call to this parser only for a health check (`/grpc.health.v1.Health/Check`, `/grpc.health.v1.Health/Watch`, `/sglang.api.v1.SglangService/HealthCheck`, `/vllm.grpc.engine.VllmEngine/HealthCheck`) or a method in `requestHandler.grpcAllowedMethods`. It answers every other unmatched gRPC method with `PERMISSION_DENIED`.

**Parameters:** None.

---

## Related Documentation
- [Parsers Index](../README.md)
