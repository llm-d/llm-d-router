# OpenAI Parser Plugin

**Type:** `openai-parser`

Parses HTTP/H2C requests and responses in the OpenAI API format. 

> [!NOTE]
> This plugin is enabled by default if no other parser is specified in `EndpointPickerConfig`. You do not need to explicitly declare it in your configuration.

Supports all standard OpenAI-compatible endpoints: completions, chat/completions, conversations, responses, embeddings, images/generations, and images/edits. 
The fields parsed out vary by endpoint: the request's input content (prompt, messages, or input), the streaming mode, and token usage from responses that report it. 
The images/edits endpoint accepts multipart/form-data.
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
> The multipart body of `/v1/audio/transcriptions` and `/v1/audio/translations` is
> not rewritten. For endpoints labeled `llm-d.ai/engine-type: vllm`, EPP sets
> `X-Vllm-Priority` to the resolved priority instead, which vLLM reads ahead of a
> client `priority` form field.

> [!NOTE]
> Requesting usage in chat completions and completions streams is controlled by the global switch
> `requestHandler.requestStreamUsage` (bool, default: `false`). See
> [EPP token metrics](../../../../../../../docs/metrics.md#request-and-latency).

---

## Related Documentation
- [Parsers Index](../README.md)
