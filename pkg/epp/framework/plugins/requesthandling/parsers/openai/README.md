# OpenAI Parser Plugin

**Type:** `openai-parser`

Parses HTTP/H2C requests and responses in the OpenAI API format. 

> [!NOTE]
> This plugin is enabled by default if no other parser is specified in `EndpointPickerConfig`. You do not need to explicitly declare it in your configuration.

Supports all standard OpenAI-compatible endpoints: completions, chat/completions, conversations, responses, embeddings, images/generations, and images/edits. 
The fields parsed out vary by endpoint: the request's input content (prompt, messages, or input), the streaming mode, and token usage from responses that report it. 
The images/edits, videos, audio/transcriptions, and audio/translations endpoints accept multipart/form-data. An `InferenceModelRewrite` replaces the value of the form's `model` field, or adds the field when the form has none, and forwards the other parts unchanged.
The embeddings endpoint also accepts vLLM's chat-style input: `messages` holding one conversation or a list of conversations, or the same conversations in `input`. Media parts in those messages are read as multimodal items.

**Parameters:** None.

> [!NOTE]
> Priority propagation is controlled by a single global switch,
> `requestHandler.propagatePriority` (bool, default: `false`), not per parser. When
> enabled, the EPP injects the resolved request priority into the outgoing request
> body's `priority` field (client-supplied `priority` is replaced so backend-native
> priority scheduling is governed by EPP). When disabled, the request body is
> forwarded unchanged. When enabled, EPP also removes a client `X-Vllm-Priority`
> header, which vLLM would otherwise read ahead of the body `priority` field.

> [!NOTE]
> Requesting usage in chat completions and completions streams is controlled by the global switch
> `requestHandler.requestStreamUsage` (bool, default: `false`). See
> [EPP token metrics](../../../../../../../docs/metrics.md#request-and-latency).

---

## Related Documentation
- [Parsers Index](../README.md)
