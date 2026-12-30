# Vertex AI Parser Plugin

The Vertex AI Parser plugin (`vertexai-parser`) implements the `fwkrh.Parser` interface for the Vertex AI gRPC API. It enables the `llm-d-router` to parse and route incoming Vertex AI gRPC requests and extract metrics from their responses.

## How it Works

Vertex AI's flexible prediction services wrap standard OpenAI-compatible payloads inside gRPC protobuf envelopes. Instead of fully re-implementing the JSON parsing, the Vertex AI parser acts as a wrapper that:
1. **Parses the outer gRPC frame** to extract the raw protobuf payload.
2. **Unmarshals the protobuf request** into the corresponding Vertex AI message type.
3. **Extracts the inner JSON payload** from the embedded `HttpBody`.
4. **Delegates to the OpenAI parser** by cloning the HTTP headers, setting the path to an OpenAI-compatible route, and passing the extracted JSON.
5. **Packages the results**, including the original protobuf request in the `Payload` metadata so downstream plugins can access the full gRPC context.

## Supported gRPC Methods

The parser automatically matches incoming requests based on the `:path` header suffix:

| gRPC Method Suffix | Protocol Message | Inner OpenAI Path | Description |
| :--- | :--- | :--- | :--- |
| `PredictionService/ChatCompletions` | `aiplatformpb.ChatCompletionsRequest` | `/v1/chat/completions` | OpenAI-compatible Chat Completions service. |
| `PredictionService/StreamRawPredict` | `aiplatformpb.StreamRawPredictRequest` | `/v1/responses` | Streaming raw prediction service. |
| `PredictionService/RawPredict` | `aiplatformpb.RawPredictRequest` | `/v1/responses` | Non-streaming raw prediction service. |

The parser records the inner path on `InferenceRequestBody.ParsedPath` and leaves the wire `:path` header unchanged. Because `disagg-profile-handler` checks `ParsedPath` to select P/D routes, parsers must set `ParsedPath` only when a downstream proxy unwraps the envelope before P/D dispatch; without downstream unwrapping, `pd-sidecar` forwards the raw gRPC method to the decoder catch-all and ignores the prefill pick.

## Response Parsing

For responses, the parser:
1. Extracts the gRPC payload and unmarshals it into `httpbody.HttpBody`.
2. Extracts the raw JSON data from the body.
3. Delegates to the OpenAI parser to extract token usage metrics (`prompt_tokens`, `completion_tokens`, `total_tokens`) which are then recorded by the router.

## Vertex AI REST Parser (`vertexai-rest-parser`)

A Vertex AI dedicated endpoint forwards requests over HTTP, with the model server's payload as the request body, e.g. `POST /v1/projects/P/locations/L/endpoints/E:rawPredict`. `vertexai-rest-parser` handles that traffic on `http` pools; `vertexai-parser` stays the gRPC parser for `kubernetes.io/h2c` pools.

| Claim | Kind | Notes |
| :--- | :--- | :--- |
| `:predict`, `:rawPredict`, `:streamRawPredict` | Path suffix | Custom-method suffixes; each needs its own claim |
| `chat/completions` | Path suffix | The endpoint's OpenAI-compatible route |
| `invoke` | Path segment | Matches `.../invoke/<anything>`; the tail is container-defined |

A request identified as an OpenAI API call is delegated to the OpenAI parser, and rejected with the OpenAI parser's error (400) if the payload fails validation. It is identified, in order:

1. by an invoke path whose tail names an OpenAI API (`v1/chat/completions`, `v1/completions`, `v1/embeddings`, `v1/responses`, with or without `v1/`);
2. by the endpoint's `chat/completions` route;
3. by an unambiguous payload field: `messages` → `/chat/completions`, `prompt` → `/completions`. A bare `input` is shared by embeddings and Responses, so it does not identify a request.

Requests delegated to the OpenAI parser get the same request rewrites as with `openai-parser`: model-name rewrites, priority rewriting (`propagatePriority`), and stream-usage injection (`requestStreamUsage`). The parser translates the Vertex AI wire path to the OpenAI route above before delegating.

Any other request (for example a TensorFlow `{"instances": [...]}` body) is forwarded unchanged as an opaque response. EPP still tracks the request until its response ends, so in-flight load scorers can tell busy replicas from idle ones.

## Configuration

To enable the Vertex AI parser, configure it in your `EndpointPickerConfig` under the `requestHandler` section:

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
requestHandler:
  parsers:
  - pluginRef: vertexai-parser
plugins:
  - name: vertexai-parser
    type: vertexai-parser
```

No additional parameters are required.
