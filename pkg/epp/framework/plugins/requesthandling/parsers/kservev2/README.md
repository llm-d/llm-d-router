# KServe v2 gRPC Parser

`kservev2-parser` is an **Alpha** parser plugin for the KServe v2 gRPC inference API (`inference.GRPCInferenceService`), including Triton Inference Server deployments with TensorRT-LLM backends. Because it is registered at Alpha stability, EPP startup requires `--allow-experimental-plugins` whenever a configuration references it.

## Claimed Paths and Protocols

* Path suffixes (boundary-matched, supporting gateway prefixes): `inference.GRPCInferenceService/ModelInfer`, `inference.GRPCInferenceService/ModelStreamInfer`
* Protocol: `kubernetes.io/h2c`

`ModelStreamInfer` is bidirectional at the protobuf level. On EPP's buffered request path, `kservev2-parser` supports the standard Triton decoupled flow of one client request frame followed by immediate send-side half-close; additional client request frames on the same stream are rejected.

Other `inference.GRPCInferenceService` RPCs (`ServerLive`, `ServerReady`, `ServerMetadata`, `ModelReady`, `ModelMetadata`, `RepositoryIndex`) are not claimed. Configure `passthrough-parser` after `kservev2-parser` and list those full method names in `requestHandler.grpcAllowedMethods` to forward them.

## Configuration

All fields are optional and default to Triton TensorRT-LLM tensor conventions. Unknown JSON fields, trailing JSON data, whitespace-padded names, and duplicate resolved names are rejected at startup.

| Field | Default | Role |
| --- | --- | --- |
| `inputIdsTensor` | `input_ids` | Pre-tokenized prompt token IDs (`INT8`..`INT64`, `UINT8`..`UINT64`) |
| `textInputTensor` | `text_input` | Text prompt (`BYTES`) |
| `inputLengthsTensor` | `input_lengths` | Effective token length used to slice `input_ids` (`INT8`..`INT64`, `UINT8`..`UINT64`) |
| `requestOutputLenTensor` | `request_output_len` | Requested output token cap mapped to `MaxOutputTokens` (`INT8`..`INT64`, `UINT8`..`UINT64`) |

Run EPP with `--allow-experimental-plugins` when enabling this configuration:

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
- name: kservev2Parser
  type: kservev2-parser
- name: passthroughParser
  type: passthrough-parser
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
requestHandler:
  parsers:
  - pluginRef: kservev2Parser
  - pluginRef: passthroughParser
  grpcAllowedMethods:
  - /inference.GRPCInferenceService/ServerLive
  - /inference.GRPCInferenceService/ModelReady
```

## Request and Response Behavior

* Scans `ModelInferRequest` at the protobuf wire level without decoding uninspected tensor values. Supports both typed `InferTensorContents` (packed and unpacked repeated integer encodings plus `bytes_contents`) and positional `raw_input_contents` (little-endian integers and 4-byte length-prefixed `BYTES`).
* Enforces request-wide exclusion between typed `contents` and `raw_input_contents`: if `raw_input_contents` is non-empty, its length must match `inputs` and no input tensor (recognized or unrecognized) may carry field `5` (`contents`).
* Rejects matched tensors above rank 2, mismatched datatypes, unexpected `InferTensorContents` fields, overflowing shapes or integer bounds, and inputs exceeding defense-in-depth limits (1024 `inputs` / `raw_input_contents` entries, rank 16 during shape scanning, 2M elements on integer tensors, 16 MiB `BYTES`). Token ID slices are allocated only after validating payload length against the declared shape.
* When `input_ids` is present (including empty `[0]` or `[1, 0]` tensors), it takes precedence over `text_input`, is sliced by `input_lengths` when provided (clamping values above `len(input_ids)`), and populates `TokenizedRequest` directly when non-empty so `token-producer` bypasses re-tokenization.
* When `input_ids` is absent and `text_input` is non-empty, the parser sets `Generate.Text` and leaves `TokenizedRequest` unset for `token-producer`.
* Requests with `batch > 1` on any matched tensor (including zero-width `[2, 0]` shapes) or without a non-empty prompt still undergo wire and bounds validation and fall back with empty `Generate`, `TokenizedRequest: nil`, and `MaxOutputTokens: nil`.
* Implements `ModelNameRewriter` by splicing `ModelInferRequest.model_name` (field 1) into a fresh framed copy without aliasing the caller's buffer.
* Unary `ModelInfer` sets `OpaqueResponse: true` for zero-buffer passthrough. Decoupled `ModelStreamInfer` counts non-error `infer_response` frames in `StreamedEvents`, validates nested `infer_response` messages inline, ignores unknown stream fields (`3..N`) for proto3 forward compatibility, and skips frames carrying non-empty `error_message` without emitting spurious parse errors. `Usage` remains `nil` because KServe v2 responses carry no token usage object. Direct `ParseResponse` calls carrying an explicit unary `ModelInfer` `:path` return `nil, nil`.
