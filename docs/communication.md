# Pipeline Communication Protocol

This document describes the request and response formats for each stage of the coordinator pipeline. The pipeline implements the vLLM disaggregated serving protocol for multimodal inference.

> [!NOTE] 
> The encode and prefill steps support three request protocols: `/inference/v1/generate`, `/v1/chat/completions`, and `/v1/responses`. The latter two are the OpenAI formats; `/v1/responses` is forwarded on its own path and carries its prompt in an `input` array of `input_text`/`input_image` parts rather than in `messages`. 
The `/inference/v1/generate` format is the preferred protocol as it naturally implements tokens-in protocol, and eliminates additional tokenization.
However, it is relatively new and may contain bugs. The `/v1/chat/completions` format is available as a fallback option, reusing the existing well-tested chat completions endpoint. The active protocol is controlled by the `worker_format` configuration (see [Request Format Configuration](#request-format-configuration)).

## Table of Contents

- [Pipeline Overview](#pipeline-overview)
- [Stage 1: replace-media-urls](#stage-1-replace-media-urls)
- [Stage 2: render](#stage-2-render)
- [Stage 3: conditional-decode](#stage-3-conditional-decode)
- [Stage 4: encode (fan-out, one per media entry)](#stage-4-encode-fan-out-one-per-media-entry)
- [Stage 5: prefill](#stage-5-prefill)
- [Stage 6: decode](#stage-6-decode)
- [x-llm-d-epp-profile Header and Routing](#x-llm-d-epp-profile-header-and-routing)
- [Request Format Configuration](#request-format-configuration)
- [Completions Requests (/v1/completions)](#completions-requests-v1completions)
- [Responses Requests (/v1/responses)](#responses-requests-v1responses)
- [Messages Requests (/v1/messages)](#messages-requests-v1messages)
- [Text-Only Requests (no media)](#text-only-requests-no-media-v1chatcompletions)
- [Generate Requests (/inference/v1/generate)](#generate-requests-inferencev1generate)
- [Questions](#questions)

## Pipeline Overview

```
Client Request (/v1/chat/completions, /v1/responses, /v1/messages, /v1/completions, or /inference/v1/generate)
    |
    |--- /inference/v1/generate (tokens-in)?
    |        YES --> skip replace-media-urls; render parses token_ids and features
    |                from the body directly (no upstream call), go to [conditional-decode]
    |
    |--- /v1/completions with token array prompt?
    |        YES --> skip to [conditional-decode]
    |
    |--- /v1/completions (text prompt)?
    |        YES --> skip replace-media-urls, go to [render]
    |
    v
[replace-media-urls] - Fan-out downloads media (image, audio, video), converts to base64 data URIs
    |                    (skipped for /v1/completions and for /v1/chat/completions,
    |                    /v1/responses, or /v1/messages without media parts)
    v
[render] - Tokenizes prompt, produces token_ids and per-modality media metadata
    |         (skipped for /v1/completions with token array prompt)
    v
[conditional-decode] - Attempts decode with token_ids;
    |                     on a cache miss (204 or 412), continues pipeline; otherwise returns response
    |
    |--- /v1/completions, or /v1/chat/completions, /v1/responses, or /v1/messages without multi media content --> skip encode, go to [prefill]
    |
    |--- /inference/v1/generate --> skip encode (prefill encodes inline from kwargs_data), go to [prefill]
    |
    v
[encode] - Fan-out: one request per media entry, runs the encoder
    |
    v
[prefill] - Single request with encoder outputs; full token sequence too, in the generate format
    |
    v
[decode] - Forwards to decode worker, streams response back to client
```

All requests from the coordinator to workers include the `x-llm-d-epp-profile` HTTP header indicating the pipeline stage (see [x-llm-d-epp-profile Header and Routing](#x-llm-d-epp-profile-header-and-routing)).

---

## Stage 1: replace-media-urls

Downloads external `image_url`, `audio_url`, and `video_url` references and replaces them with inline data URIs in the request body. Inline `input_audio` parts already carry their bytes and are validated and size-checked in place.

**Skipped for `/v1/completions` requests** (completions cannot contain multimedia content).

The worked examples below use images throughout; audio and video take the same path, with `audio_url` / `video_url` / `input_audio` parts and `audio` / `video` keys wherever an example shows `image`.

### Input

The original client request body (OpenAI-compatible chat completion format):

```json
{
  "model": "llava-v1.5-7b",
  "stream": false,
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "Describe these images"},
        {
          "type": "image_url",
          "image_url": {"url": "https://example.com/photo1.jpg"}
        },
        {
          "type": "image_url",
          "image_url": {"url": "https://example.com/photo2.png"}
        }
      ]
    }
  ]
}
```

For `/v1/responses`, the same images arrive in an `input` array. The part types
are `input_text` and `input_image`, and an `input_image` part carries its URL as
a bare string rather than a nested `{"url": ...}` object:

```json
{
  "model": "llava-v1.5-7b",
  "stream": false,
  "input": [
    {
      "role": "user",
      "content": [
        {"type": "input_text", "text": "Describe these images"},
        {"type": "input_image", "image_url": "https://example.com/photo1.jpg"},
        {"type": "input_image", "image_url": "https://example.com/photo2.png", "detail": "high"}
      ]
    }
  ]
}
```

An `input_image` part whose `image_url` is not a string (a `file_id` reference to
a previously uploaded file) is rejected with 400: the router never stored that
file, and the fan-out indexes image parts by position, so skipping one would
encode the wrong image.

### Output (mutates RequestContext)

- `reqCtx.Body["messages"]` (or `reqCtx.Body["input"]` for `/v1/responses`) - media URLs replaced with `data:<mime>;base64,<data>` URIs
- `reqCtx.MultimodalEntries` - one entry per media part, tagged with the modality it came from:

```go
[]MultimodalEntry{
    {Modality: "image"},
    {Modality: "image"},
}
```

A request mixing modalities seeds one entry per part in request-walker order, so a body carrying an image, then audio, then another image yields:

```go
[]MultimodalEntry{
    {Modality: "image"},
    {Modality: "audio"},
    {Modality: "image"},
}
```

This step sets `Modality` only; [render](#stage-2-render) fills in `Hash`, `KwargsData`, and `Placeholder`.

The entry does **not** carry the media bytes. They stay on the request body -- in the `data:` URI this step wrote, or in `input_audio.data` where the client put them -- so a large payload is not duplicated on `reqCtx`.

An entry's absolute position in the slice carries no meaning on its own: every step pairs an entry with its content part by counting entries of the same `Modality`, so the `i`-th `audio` entry pairs with the `i`-th audio part.

---

## Stage 2: render

Sends the request body to the rendering/tokenization service. Returns the full tokenized prompt and (for chat completions or responses with images) per-image metadata: hashes, placeholder positions, and kwargs.

The render step routes to one of four upstream paths depending on the original client request:

| Original client path     | Render endpoint                              | Skipped when                                  |
|--------------------------|----------------------------------------------|-----------------------------------------------|
| `/v1/chat/completions`   | `POST <rendering_service_address>/v1/chat/completions/render` | never                                         |
| `/v1/responses`          | `POST <rendering_service_address>/v1/responses/render` | never                                         |
| `/v1/messages`           | `POST <rendering_service_address>/v1/messages/render` | never                                         |
| `/v1/completions`        | `POST <rendering_service_address>/v1/completions/render`      | `prompt` is already a token array (`[]uint32`)   |

Batched completions prompts (`[]string` and `[][]uint32`) are rejected by the coordinator before the upstream call.

The `/v1/responses/render` endpoint returns the same response shape as `/v1/chat/completions/render` (a single JSON object); `/v1/completions/render` returns a one-element JSON array of that same object. The coordinator handles both shapes; the asymmetry is documented per subsection below.

---

### 2.A `/v1/chat/completions/render`

#### Request

```
POST <rendering_service_address>/v1/chat/completions/render
Content-Type: application/json
```

Body is the full `reqCtx.Body` (with data: URIs from stage 1). When the render step sets `mm_payload: none` (the default is `tensors`), the render copy also carries `"mm_payload": "none"` and its deprecated alias `"return_mm_kwargs": false`; both are added to the render copy only, and later stages see the client body without them. A body that sets `mm_processor_kwargs` or `media_io_kwargs` is rendered without them, so render returns the tensors: both fields change preprocessing and feed vLLM's multimodal hash, and the generate format's `content_parts` path preprocesses media at the deployment defaults (vLLM's `/v1/messages` accepts neither field for the same reason; see [Stage 5](#stage-5-prefill)).

```json
{
  "model": "llava-v1.5-7b",
  "stream": false,
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "Describe these images"},
        {
          "type": "image_url",
          "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ..."}
        },
        {
          "type": "image_url",
          "image_url": {"url": "data:image/png;base64,iVBORw0K..."}
        }
      ]
    }
  ]
}
```

#### Response (single object)

The renderer echoes the request shape back with three load-bearing fields populated: `token_ids`, `features`, and `request_id`. It also fills in `sampling_params` defaults and several status fields used downstream (`priority`, `stream`, `stream_options`, `cache_salt`, `kv_transfer_params: null`). The coordinator only consumes `token_ids` and `features`; everything else is ignored at this stage.

```json
{
  "token_ids": [
    151644, 872, 198, 74785, 419, 2168, 13,
    151652,
    151655, 151655, 151655, "...(70 placeholder tokens total)...", 151655,
    151653, 151645, 198, 151644, 77091, 198
  ],
  "features": {
    "mm_hashes": {
      "image": ["2b622017706939546ca39ffbc7b610fe1fcbd4f9154d33b4ef13aaf5860c473e"]
    },
    "mm_placeholders": {
      "image": [
        {"offset": 8, "length": 70}
      ]
    },
    "kwargs_data": {
      "image": ["<base64-encoded-msgpack: pixel_values + image_grid_thw>"]
    }
  },
  "request_id": "chatcmpl-97b08c103dc4558e",
  "model": "Qwen/Qwen3-VL-2B-Instruct",
  "stream": false,
  "stream_options": null,
  "priority": 0,
  "cache_salt": null,
  "kv_transfer_params": null,
  "sampling_params": {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0,
    "presence_penalty": 0,
    "frequency_penalty": 0,
    "repetition_penalty": 1,
    "max_tokens": 262060,
    "stop": [],
    "stop_token_ids": [],
    "bad_words": [],
    "output_kind": 2,
    "skip_clone": true,
    "skip_reading_prefix_cache": false
  }
}
```

##### `features` field

Three per-modality maps, each keyed by modality name (`"image"`, `"video"`, `"audio"`):

| Field                       | Element type                       | Length     | Meaning                                                                                               |
|-----------------------------|------------------------------------|------------|-------------------------------------------------------------------------------------------------------|
| `features.mm_hashes`        | `string` (hex digest)              | one per image | Stable content hash of each image. Used as the routing key for EC handoff and decode-side affinity. |
| `features.mm_placeholders`  | `{offset: int, length: int, is_embed?: bool[] \| null}` | one per image | Position of each image's placeholder span inside the full `token_ids` array. `is_embed`, when non-null, has `length` entries marking the span positions that take an embedding (a Qwen3-VL video interleaves timestamp text tokens). |
| `features.kwargs_data`      | `string` (base64 of msgpack blob)  | one per image | Serialized `MultiModalKwargsItem` containing `pixel_values` and `image_grid_thw`. Encoder consumes this directly so it can skip the image preprocessor. Dominates response size (~1 MB per HD image). |

Wire-size example (the test payload above, single 200×300 JPG against Qwen3-VL-2B):

| Field                                     | Size                       |
|-------------------------------------------|----------------------------|
| `len(token_ids)`                          | 84 (7 prefix + 70 image + 7 suffix) |
| `features.mm_hashes["image"]`             | 1 entry, 64-char hex       |
| `features.mm_placeholders["image"]`       | 1 entry: `{offset: 8, length: 70}` |
| `features.kwargs_data["image"][0]`        | 1,147,128 bytes (base64)   |
| **Total response size**                   | ~1.15 MB                   |

For text-only chat completions (no media parts), `features.mm_hashes.image`, `features.mm_placeholders.image`, and `features.kwargs_data.image` are empty arrays. A request carrying audio or video gets the same three maps keyed by `audio` / `video` instead of (or alongside) `image`.

#### Output (mutates RequestContext)

For the single-image example above:

- `reqCtx.TokenIDs` = the full 84-element token sequence from the response
- `reqCtx.MultimodalEntries` enriched from `features` (the example's single entry has `Modality: "image"`, set by stage 1 and left untouched here):
  - `entries[0].Hash = "2b622017706939546ca39ffbc7b610fe1fcbd4f9154d33b4ef13aaf5860c473e"`
  - `entries[0].KwargsData = "<base64-encoded-msgpack blob, ~1.1 MB>"`
  - `entries[0].Placeholder = {Offset: 8, Length: 70}`

For a multi-entry request the coordinator walks `reqCtx.MultimodalEntries` in order, reading each entry's slot from the response maps for its own modality at a per-modality position counter. Writing `m` for `entries[i].Modality` and `k` for the number of earlier entries with that same modality:

- `entries[i].Hash = features.mm_hashes[m][k]`
- `entries[i].KwargsData = features.kwargs_data[m][k]`
- `entries[i].Placeholder = features.mm_placeholders[m][k]`

For an image-only request `k == i`, so this is the same positional pairing as `features.mm_hashes.image[i]`.

The coordinator validates that the per-modality lengths of `mm_hashes`, `mm_placeholders`, and `kwargs_data` each **sum** to `len(reqCtx.MultimodalEntries)`, and that every entry finds an element at its per-modality position. Either failure fails the request, so a response with the right total split across the wrong modalities is rejected rather than silently mispaired.

#### Response with `mm_payload: none`

vLLM returns `token_ids`, `mm_hashes` and `mm_placeholders` unchanged and sets `kwargs_data` and `mm_metadata` to `null`:

```json
"features": {
  "mm_hashes": {"image": ["2b622017706939546ca39ffbc7b610fe1fcbd4f9154d33b4ef13aaf5860c473e"]},
  "mm_placeholders": {"image": [{"offset": 8, "length": 70}]},
  "kwargs_data": null,
  "mm_metadata": null
}
```

The coordinator skips the `kwargs_data` length check, leaves every `KwargsData` empty, and records the configured `mm_payload` on the request context. Generate-format encode requests then carry the client's media as `content_parts` (see [Stage 4](#stage-4-encode-fan-out-one-per-media-entry)). The generate-format prefill request carries `features` with `mm_metadata` when every entry has metadata (from this response, or rebuilt from the encode response's EC descriptors) and EC coverage, and `content_parts` otherwise (see [Stage 5](#stage-5-prefill)). A renderer without the field ignores it and returns the tensors, and the request takes the `features` path.

With `ec_connector: ec-shared-storage`, the encode response carries no EC descriptors, so `mm_metadata` cannot be rebuilt and every generate-format prefill request takes the `content_parts` form. vllm-project/vllm#64997 adds `mm_metadata` to the render response.

Once the tensors are omitted, the encode and prefill workers' `/inference/v1/generate` must accept `content_parts` (vllm-project/vllm#51478) and key `ec_transfer_params` by the supplied `uuid`. A worker without `content_parts` support rejects the request: unlike a renderer without `mm_payload`, there is no fallback once render omits the tensors, so the renderer and the workers must run versions that agree.

The renderer and the workers must also agree on the multimodal processor configuration (`--mm-processor-kwargs` and the media IO defaults such as `max_pixels`). Under `tensors`, render's preprocessing decides the placeholder length in `token_ids` everywhere downstream. Under `none`, the encode worker, and the prefill worker on the `content_parts` form, preprocess the client's media again with their own configuration; a worker configured differently derives a different grid, so its expansion no longer matches the placeholder length in `token_ids`, and prefill fails or attends over a span of the wrong size.

Measured with Qwen3-VL-32B and one 640x448 JPEG, the render response is 575,449 bytes with `mm_payload: tensors` and 1,641 bytes with the tensors omitted.

---

### 2.B `/v1/completions/render`

Used only when `reqCtx.Body["prompt"]` is a string. If the prompt is already a token array (`[]uint32`), the render step short-circuits and the upstream service is not called.

#### Request

```
POST <rendering_service_address>/v1/completions/render
Content-Type: application/json
```

Body is the full `reqCtx.Body`:

```json
{
  "model": "Qwen/Qwen3-VL-2B-Instruct",
  "prompt": "hello world"
}
```

#### Response (one-element array of objects)

```json
[
  {
    "request_id": "cmpl-9442e4863f950943",
    "token_ids": [14990, 1879],
    "features": null,
    "sampling_params": {
      "presence_penalty": 0.0,
      "frequency_penalty": 0.0,
      "repetition_penalty": 1.0,
      "temperature": 0.7,
      "top_p": 0.8,
      "top_k": 20,
      "min_p": 0.0,
      "stop": [],
      "stop_token_ids": [],
      "output_kind": 2,
      "skip_clone": true,
      "bad_words": [],
      "skip_reading_prefix_cache": false
    },
    "model": "Qwen/Qwen3-VL-2B-Instruct",
    "stream": false,
    "stream_options": null,
    "cache_salt": null,
    "priority": 0,
    "kv_transfer_params": null
  }
]
```

The coordinator only reads `[0].token_ids`. All other fields (`request_id`, `sampling_params`, echoed `model`, `stream`, `stream_options`, `cache_salt`, `priority`, `kv_transfer_params`) are ignored. The coordinator requires the array to have exactly one element and fails the request otherwise (it never sends a batched prompt upstream).

`features` is `null` for completions because images are not supported on this endpoint.

#### Output (mutates RequestContext)

- `reqCtx.TokenIDs` = `[14990, 1879]`
- `reqCtx.Body["prompt"]` is rewritten from the original string to the same `[]uint32` so downstream stages see a token-array prompt, except when `echo` is set to anything other than `false`/`null` or `suffix` is non-null: those requests keep the original text `prompt` (so the engine can echo or fill in the middle) while `reqCtx.TokenIDs` is still populated.
- `reqCtx.MultimodalEntries` is left untouched (always empty for `/v1/completions`).

When render is skipped because `prompt` is already a token array, `reqCtx.TokenIDs` is populated directly from the input array and `reqCtx.Body["prompt"]` is left as-is.

---

### 2.C `/inference/v1/generate`

For a `/inference/v1/generate` client request the prompt is already tokenized, so render makes **no upstream call**. It reads the token sequence and multimodal metadata directly from the request body, validates them, and populates `RequestContext`.

#### Input

The client request body (tokens-in format):

```json
{
  "model": "Qwen/Qwen3-VL-2B-Instruct",
  "token_ids": [1, 32000, 32000, 32000, 2345, 6789],
  "features": {
    "mm_hashes": {"image": ["abc123hash"]},
    "mm_placeholders": {"image": [{"offset": 1, "length": 3}]},
    "kwargs_data": {"image": ["<base64-encoded-pixel-tensor>"]}
  },
  "sampling_params": {"max_tokens": 8}
}
```

`features` (and each `kwargs_data.image[i]`) is optional; a text-only generate request omits it. When present, the coordinator validates that every placeholder span (`offset`, `length`) lies within `token_ids`, independently of the optional `max_total_placeholder_tokens` knob, so `encode` never allocates past the prompt.

#### Output (mutates RequestContext)

- `reqCtx.TokenIDs` = the `token_ids` array from the body
- `reqCtx.MultimodalEntries` = one entry per item named in `features.mm_hashes`, populated from `features` (`Modality`, `Hash`, `Placeholder`, `KwargsData`). `mm_hashes` decides which modalities the request describes. A modality absent from `mm_hashes`, or null there, is a client error (400) when `mm_placeholders` or `kwargs_data` gives it a non-null value, even an empty array. A modality whose `mm_hashes` entry is an empty array is a 400 when either field holds an item or a non-array value for it. A modality whose `mm_hashes`, `mm_placeholders` and `kwargs_data` arrays are all empty produces no entries. The same rules apply when `worker_protocol` is `grpc`, for the modalities both protocols support. There is no request walker on this path, so entries are grouped by modality in sorted order (`audio`, `image`, `video`) and by index within each -- which still satisfies the per-modality pairing
- `reqCtx.Body` is left as-is; downstream stages read it directly

---

### 2.D `/v1/responses/render`

#### Request

```
POST <rendering_service_address>/v1/responses/render
Content-Type: application/json
```

The body is the client's Responses request, with image URLs already inlined by
[Stage 1](#stage-1-replace-media-urls):

```json
{
  "model": "llava-v1.5-7b",
  "stream": false,
  "input": [
    {
      "role": "user",
      "content": [
        {"type": "input_text", "text": "Describe these images"},
        {"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/4AAQ..."},
        {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0K..."}
      ]
    }
  ]
}
```

#### Response (single object)

Identical to [2.A](#2a-v1chatcompletionsrender): a single JSON object carrying
`token_ids` and one `features` entry per image. The render service tokenizes
whatever shape `input` holds (a plain string or an array of message items), so
this stage does not distinguish those shapes.

#### Output (mutates RequestContext)

Identical to [2.A](#2a-v1chatcompletionsrender).

---

### 2.E `/v1/messages/render`

#### Request

```
POST <rendering_service_address>/v1/messages/render
Content-Type: application/json
```

The body is the client's Messages request, with image URLs already inlined by
[Stage 1](#stage-1-replace-media-urls).

#### Response (single object)

Identical to [2.A](#2a-v1chatcompletionsrender).

#### Output (mutates RequestContext)

Identical to [2.A](#2a-v1chatcompletionsrender).

---

## Stage 3: conditional-decode

The coordinator attempts an early decode immediately after rendering. This allows the decode worker to serve the request directly if it already has the KV cache available (e.g., from a previous prefill), skipping the encode and prefill stages entirely.

The coordinator adds the `Prefer: if-available` HTTP header to signal that the decode worker should only proceed if the KV cache is already available. If the router answers 204 No Content, the pipeline continues as normal.

The `prefix-based-pd-decider` plugin answers the 204 when configured; deployments without a claiming gate plugin get 412 Precondition Failed by default, which the coordinator also treats as a cache miss (see [disaggregation.md](disaggregation.md#prefix-based-pd-decider)).

### Request (/v1/completions)

```
POST <gateway>/v1/completions
Content-Type: application/json
X-Request-ID: <request_id>
x-llm-d-epp-profile: decode
Prefer: if-available
```

If the original `prompt` is a string, it is replaced by the `token_ids` from the render response (subject to the `echo`/`suffix` exception in [2.B](#2b-v1completionsrender)), otherwise it will forward as is:

```json
{
  "model": "llava-v1.5-7b",
  "stream": false,
  "prompt": [1, 2345, 6789, 101, 202, 303]
}
```

> [!NOTE] 
> Check the cases of array of strings and array of array of number


### Request (/v1/chat/completions)

```
POST <gateway>/v1/chat/completions
Content-Type: application/json
X-Request-ID: <request_id>
x-llm-d-epp-profile: decode
Prefer: if-available
```

The original request body is sent unchanged:

```json
{
  "model": "llava-v1.5-7b",
  "stream": false,
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "Describe these images"},
        {
          "type": "image_url",
          "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ..."}
        }
      ]
    }
  ]
}
```

### Request (/v1/responses)

```
POST <gateway>/v1/responses
Content-Type: application/json
X-Request-ID: <request_id>
x-llm-d-epp-profile: decode
Prefer: if-available
```

Like chat completions, the body is sent unchanged:

```json
{
  "model": "llava-v1.5-7b",
  "stream": false,
  "input": [
    {
      "role": "user",
      "content": [
        {"type": "input_text", "text": "Describe these images"},
        {"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/4AAQ..."}
      ]
    }
  ]
}
```

**Notes:**
- The `x-llm-d-epp-profile: decode` header identifies this request as a decode attempt for routing
- The `Prefer: if-available` header signals to the decode worker that this is a conditional request - it should only proceed if the KV cache is already available
- For `/v1/completions`: the original text `prompt` is replaced with the `token_ids` array from the render response when the render step exists, except for the `echo`/`suffix` cases in [2.B](#2b-v1completionsrender)
- For `/v1/chat/completions` and `/v1/responses`: the original request body is preserved unchanged
- All other fields from the original request body (e.g., `sampling_params`, `stream`, `model`) are preserved

### Response Handling

| Status Code | Action |
|-------------|--------|
| 204 No Content | KV cache not available. Pipeline continues with encode/prefill/decode as normal. |
| 412 Precondition Failed | No conditional-decode gate plugin is configured on the router. Handled as a cache miss. |
| Other 2xx (success) | Response is propagated directly to the client. Pipeline processing stops. |
| Any other error | Generic error response is propagated to the client. Pipeline processing stops. |

> [!NOTE]
> The coordinator captures the cache-miss response headers listed in `forward_response_headers` and sends them on the later phases. A 204 has no body, and the 412 body is not consumed.

---

## Stage 4: encode (fan-out, one per media entry)

Sends one encode request per multimodal entry, whatever its modality. Each carries only the BOS token plus that entry's placeholder tokens, with `mm_hashes` and `kwargs_data` keyed under the entry's own modality. On the chat-completions path it also carries the one matching content part, located by counting parts of that modality. The encoder runs and stores the result in the EC (Embedding Cache).

**Skipped for `/v1/completions` requests** (completions cannot contain multimedia content).

Two request formats are supported (see [Request Format Configuration](#request-format-configuration)). Encode requests run in parallel (configurable concurrency via `max_parallel`).

**Common notes:**
- `token_ids[0]` is always BOS (first token from render output)
- The placeholder span is copied from `reqCtx.TokenIDs` as render produced it (model-specific, opaque)
- In HTTP generate-format `features` encode requests, `token_ids` holds the first prompt token followed by the entry's placeholder span, so the `mm_placeholders` offset is 1; `length` and any `is_embed` mask are copied from the entry

---

### Option A: /inference/v1/generate

#### Request (per image)

```
POST <gateway>/inference/v1/generate
Content-Type: application/json
X-Request-ID: <request_id>
x-llm-d-epp-profile: encode
```

For image 0 (given `token_ids[0]=1` as BOS, `token_ids[1]=32000` as placeholder token):

```json
{
  "model": "llava-v1.5-7b",
  "token_ids": [1, 32000, 32000, 32000],
  "features": {
    "mm_hashes": {"image": ["abc123hash"]},
    "mm_placeholders": {"image": [{"offset": 1, "length": 3}]},
    "kwargs_data": {"image": ["<base64-encoded-pixel-tensor-1>"]}
  },
  "sampling_params": {"max_tokens": 1}
}
```

> [!NOTE]
> Each `kwargs_data.image[i]` may be `null` (and the whole `kwargs_data` field may be absent) when the image is already resident in the multimodal cache under `mm_hashes.image[i]`. A `null` item carries no pixel tensor: the worker resolves that image from the cache by hash instead of deserializing a tensor (`token_in_token_out/serving.py`, "None -> cache hit"). The coordinator emits `null` for any entry whose `KwargsData` is empty; a `null` still occupies a slot, so the per-image slice lengths still match. The example above shows the tensor-carrying (cache-miss) form.

`model` is required by the `/inference/v1/generate` request validator and must match the served model name. Coordinator sources it from `reqCtx.Model` (populated from the inbound request body's `model` field).

#### Request when render omitted the tensors

When the render step omits the tensors (see [2.A](#response-with-mm_payload-none)), this coordinator-built encode sub-request carries the entry's media from the client request as one `content_parts` item and no `features`. vLLM expands the placeholder of a `content_parts` prompt itself, so `token_ids` is BOS plus one placeholder token:

```json
{
  "model": "llava-v1.5-7b",
  "token_ids": [1, 32000],
  "content_parts": [
    {"type": "image_url", "url": "data:image/jpeg;base64,/9j/4AAQ...", "uuid": "abc123hash"}
  ],
  "sampling_params": {"max_tokens": 1}
}
```

The part type is `image_url`, `audio_url` or `video_url` by modality. `url` is the media URL from the client part; an inline `input_audio` part becomes a `data:` URL. `uuid` is the entry's render hash, so the encode response keys `ec_transfer_params` by the same hash prefill looks up. The client's `cache_salt`, when set, is forwarded as well: vLLM scopes an item's hash to it (vllm-project/vllm#70850), and the prefill request carries it too.

The EPP reads `token_ids`, which is far shorter here than the prompt the worker runs. The request therefore carries `x-llm-d-mm-placeholder-spans: 1:4096:image:abc123hash`, one `collapsed_offset:expanded_length:modality:hash` entry per collapsed span, with offsets into its own `token_ids`. An EPP that trusts the coordinator (see [Caller fields](coordinator_architecture.md#caller-fields)) rebuilds the expanded prompt and its multimodal features from the header; any other EPP drops it and routes on the collapsed prompt. The header never reaches the worker. The coordinator leaves it out when it would exceed 32 KiB together with its copy in the signed routing proof (about 190 items), or when a hash does not fit into a header, which a client-supplied `uuid` can cause.

#### Response

```json
{
  "request_id": "generate-tokens-abc123",
  "choices": [],
  "ec_transfer_params": {
    "abc123hash": {
      "peer_host": "10.0.0.1",
      "peer_port": 5501,
      "size_bytes": 2359296,
      "nixl_agent_metadata_b64": "TklYTA..."
    }
  }
}
```

---

### Option B: /v1/chat/completions

#### Request (per image)

```
POST <gateway>/v1/chat/completions
Content-Type: application/json
X-Request-ID: <request_id>
x-llm-d-epp-profile: encode
```

Each request contains a single image from the original message (without text content); the worker extracts pixel data from the image_url directly and derives its own mm_hash from the image content:

For image 0:

```json
{
  "model": "llava-v1.5-7b",
  "messages": [
    {
      "role": "user",
      "content": [
        {
          "type": "image_url",
          "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ..."}
        }
      ]
    }
  ],
  "max_tokens": 1
}
```

#### Response

```json
{
  "id": "chatcmpl-abc123",
  "choices": [],
  "ec_transfer_params": {
    "abc123hash": {
      "peer_host": "10.0.0.1",
      "peer_port": 5501,
      "size_bytes": 2359296,
      "nixl_agent_metadata_b64": "TklYTA..."
    }
  }
}
```

---

### Option C: /v1/responses

#### Request (per image)

```
POST <gateway>/v1/responses
Content-Type: application/json
X-Request-ID: <request_id>
x-llm-d-epp-profile: encode
```

Same single-image fan-out as Option B, in the Responses shape. The client's
`input_image` part is forwarded unchanged, so the data URI it carries as a bare
string and any sibling fields such as `detail` come along with it:

For image 0:

```json
{
  "model": "llava-v1.5-7b",
  "input": [
    {
      "role": "user",
      "content": [
        {"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/4AAQ..."}
      ]
    }
  ],
  "max_output_tokens": 1,
  "stream": false,
  "store": false
}
```

`max_output_tokens` is the Responses output cap, in place of chat completions'
`max_tokens` and `max_completion_tokens`. `stream` is forced to `false` and
`store` to `false`, since the sub-request exists only to prime the encoder cache.

#### Response

Identical to Option B.

---

### Option D: /v1/messages

#### Request (per image)

```
POST <gateway>/v1/messages
Content-Type: application/json
X-Request-ID: <request_id>
x-llm-d-epp-profile: encode
```

Same single-image fan-out as Option B, in the Messages shape. The client's
`image` block is forwarded unchanged, so the encoder parses it through the same
Anthropic conversion as the prefill worker:

```json
{
  "model": "llava-v1.5-7b",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image", "source": {"type": "url", "url": "data:image/jpeg;base64,/9j/4AAQ..."}}
      ]
    }
  ],
  "max_tokens": 1,
  "stream": false
}
```

`max_tokens` is the Messages output cap. The client's `mm_processor_kwargs` and
`media_io_kwargs` are not forwarded: vLLM's `/v1/messages` accepts neither, so
the prefill worker hashes the image at the deployment defaults and the encoder
has to as well. The client's `cache_salt` is forwarded, as in the other
formats, because vLLM scopes the image's hash to it.

#### Response

Identical to Option B.

---

### Response fields (all formats)

The `ec_transfer_params` map is keyed by mm_hash, with each value containing:
- `peer_host` - the host where the encoded embedding is stored
- `peer_port` - the port for the EC transfer
- `size_bytes` - size of the encoded embedding in bytes
- `nixl_agent_metadata_b64` - base64-encoded NIXL agent metadata for direct transfer

> [!NOTE]
> Format of `ec_transfer_params` depends on the EC_Connector

### Output (mutates RequestContext)

- `reqCtx.ECTransferParams` = ordered list matching MultimodalEntries:

```go
[]map[string]any{
    {"abc123hash": {"peer_host": "10.0.0.1", "peer_port": 5501, "size_bytes": 2359296, "nixl_agent_metadata_b64": "TklYTA..."}},
    {"def456hash": {"peer_host": "10.0.0.2", "peer_port": 5502, "size_bytes": 2359296, "nixl_agent_metadata_b64": "QWdlbnQ..."}},
}
```

---

## Stage 5: prefill

Sends a single prefill request combining the request body with either `ec_transfer_params` from the encode stage or the image metadata needed to encode inline, depending on format. In the generate format, no encode stage ran (see [Generate Requests](#generate-requests-inferencev1generate)): the body carries the full token sequence and image metadata (`features`, including `kwargs_data`), and the prefill worker encodes the images itself. In the chat-completions format, the original messages are forwarded unchanged and the worker re-tokenizes the text prompt itself, but does not re-encode images: `ec_transfer_params` from the separate encode stage lets it retrieve the already-computed embeddings instead. The prefill worker computes KV cache and stores it for the decode worker.

Two request formats are supported (see [Request Format Configuration](#request-format-configuration)).

**Common notes:**
- For HTTP JSON and vLLM gRPC, the coordinator limits each encode and prefill response to 8 MiB. Decode keeps the client's options for prompt text, token IDs, and log probabilities. Its responses are exempt from this limit.
- `ec_transfer_params` is a flat map keyed by mm_hash (same format as the encode response), merging all per-image entries from the encode stage
- `kv_transfer_params.do_remote_decode = true, do_remote_prefill = false` tells the prefill worker to store KV cache for remote decode
- In the generate format, `mm_placeholders` use the original offsets from the render response (positions in the full token sequence) and carry the entry's `is_embed` mask, from render or the client's `features`, when one is set
- Every coordinator phase request carries the same coordinator-owned `x-llm-d-revision-decision-id`. Revision-aware EPP plugins can use it to coordinate one revision across parallel encode requests. A client-provided value is always replaced.
- Response headers listed in the pipeline's `forward_response_headers` allowlist are selected from each response-producing phase and sent with later requests. The allowlist defaults to `x-llm-d-disagg-revision`; declaring it replaces that default. Fan-out phases select the most frequent value of each header. Client-supplied values for listed headers are discarded. This can carry EPP-stamped revision and topology metadata across encode, prefill, and decode.

---

### Option A: /inference/v1/generate

#### Request

```
POST <gateway>/inference/v1/generate
Content-Type: application/json
X-Request-ID: <request_id>
x-llm-d-epp-profile: prefill
```

```json
{
  "request_id": "req-abc-123",
  "model": "llava-v1.5-7b",
  "token_ids": [1, 32000, 32000, 32000, 32000, 32000, 32000, 2345, 6789],
  "features": {
    "mm_hashes": {"image": ["abc123hash", "def456hash"]},
    "mm_placeholders": {"image": [
      {"offset": 1, "length": 3},
      {"offset": 4, "length": 3}
    ]},
    "kwargs_data": {"image": ["<base64-encoded-pixel-tensor-1>", "<base64-encoded-pixel-tensor-2>"]}
  },
  "kv_transfer_params": {"do_remote_decode": true, "do_remote_prefill": false},
  "sampling_params": {"max_tokens": 1}
}
```

`model` is required by the `/inference/v1/generate` request validator and must match the served model name. Coordinator sources it from `reqCtx.Model` (populated from the inbound request body's `model` field).

`kwargs_data` carries the same per-image base64 tensors from the render step (same values sent to the encode stage). Each blob is a msgpack-serialized `MultiModalKwargsItem` containing both `pixel_values` and `image_grid_thw` (and any other model-specific keys). The prefill worker needs `image_grid_thw` to compute mRoPE (multimodal Rotary Position Embedding) positional encodings for the visual tokens.

#### Request when render omitted the tensors

When the render step omits the tensors and prefill does not send `features` (see [2.A](#response-with-mm_payload-none)), the request carries one `content_parts` item per entry, in entry order, and no `features`. Each placeholder span in `token_ids` is collapsed to its first token; the worker re-expands the prompt to the token sequence render produced. The collapse relies on each span being a uniform run of one placeholder token, the shape of Qwen-VL image spans and the form validated here; a span that is not one repeated token (such as a Qwen3-VL video span, which interleaves timestamp text tokens and can carry an `is_embed` mask) fails the request rather than sending a prompt the worker would expand differently. This path sends no `is_embed` mask. The `features` form keeps the expanded ids and forwards render's `is_embed` mask, so it handles such spans. `ec_transfer_params` from the encode stage is sent as in the `features` form. The request carries the `x-llm-d-mm-placeholder-spans` header of [Stage 4](#stage-4-encode-fan-out-one-per-media-entry) with one entry per item, here `1:4096:image:abc123hash,2:2048:image:def456hash`:

```json
{
  "request_id": "req-abc-123",
  "model": "llava-v1.5-7b",
  "token_ids": [1, 32000, 32000, 2345, 6789],
  "content_parts": [
    {"type": "image_url", "url": "data:image/jpeg;base64,/9j/4AAQ...", "uuid": "abc123hash"},
    {"type": "image_url", "url": "data:image/png;base64,iVBORw0K...", "uuid": "def456hash"}
  ],
  "ec_transfer_params": {"abc123hash": {"...": "..."}, "def456hash": {"...": "..."}},
  "kv_transfer_params": {"do_remote_decode": true, "do_remote_prefill": false},
  "sampling_params": {"max_tokens": 1}
}
```

#### Response

```json
{
  "request_id": "generate-tokens-abc123",
  "choices": [
    {"index": 0, "logprobs": null, "finish_reason": "length", "token_ids": [28715], "routed_experts": null}
  ],
  "prompt_logprobs": null,
  "kv_transfer_params": {
    "do_remote_prefill": true,
    "do_remote_decode": false,
    "remote_block_ids": [[1, 2, 4]],
    "remote_engine_id": "e1101616-bf27-4687-bd0b-05970390868e",
    "remote_request_id": "generate-tokens-abc123",
    "remote_host": "10.0.0.42",
    "remote_port": 5600,
    "tp_size": 1,
    "remote_num_tokens": 318
  },
  "ec_transfer_params": null
}
```

`kv_transfer_params` carries the remote-prefill handoff the decode worker needs to pull the KV cache (`remote_engine_id`, `remote_block_ids`, `remote_host`/`remote_port`, `remote_num_tokens`). `ec_transfer_params` is `null` in the prefill response.

---

### Option B: /v1/chat/completions

#### Request

```
POST <gateway>/v1/chat/completions
Content-Type: application/json
X-Request-ID: <request_id>
x-llm-d-epp-profile: prefill
```

```json
{
  "model": "llava-v1.5-7b",
  "stream": false,
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "Describe these images"},
        {
          "type": "image_url",
          "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ..."}
        },
        {
          "type": "image_url",
          "image_url": {"url": "data:image/png;base64,iVBORw0K..."}
        }
      ]
    }
  ],
  "ec_transfer_params": {
    "abc123hash": {"peer_host": "10.0.0.1", "peer_port": 5501, "size_bytes": 2359296, "nixl_agent_metadata_b64": "TklYTA..."},
    "def456hash": {"peer_host": "10.0.0.2", "peer_port": 5502, "size_bytes": 2359296, "nixl_agent_metadata_b64": "QWdlbnQ..."}
  },
  "kv_transfer_params": {"do_remote_decode": true, "do_remote_prefill": false},
  "max_tokens": 1
}
```

#### Response

```json
{
  "id": "chatcmpl-abc123",
  "choices": [],
  "kv_transfer_params": {
    "block_id": "block-999",
    "peer_host": "10.0.0.42",
    "peer_port": 7777
  }
}
```

---

### /v1/completions format

For `/v1/completions` requests (no images, no encode stage):

#### Request

```
POST <gateway>/v1/completions
Content-Type: application/json
X-Request-ID: <request_id>
x-llm-d-epp-profile: prefill
```

```json
{
  "request_id": "req-abc-123",
  "model": "llava-v1.5-7b",
  "prompt": [1, 2345, 6789, 101, 202, 303],
  "kv_transfer_params": {"do_remote_decode": true, "do_remote_prefill": false},
  "max_tokens": 1
}
```

No `features` or `ec_transfer_params` (no images); `prompt` contains the token array.

#### Response

```json
{
  "id": "cmpl-abc123",
  "choices": [],
  "kv_transfer_params": {
    "block_id": "block-999",
    "peer_host": "10.0.0.42",
    "peer_port": 7777
  }
}
```

---

### /v1/responses format

The Responses body is cloned and enriched as in Option B, in the Responses
request shape, with the Responses output cap and `store` pinned to `false`:

#### Request

```
POST <gateway>/v1/responses
Content-Type: application/json
X-Request-ID: <request_id>
x-llm-d-epp-profile: prefill
```

```json
{
  "model": "llava-v1.5-7b",
  "stream": false,
  "input": [
    {
      "role": "user",
      "content": [
        {"type": "input_text", "text": "Describe these images"},
        {"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/4AAQ..."},
        {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0K..."}
      ]
    }
  ],
  "ec_transfer_params": {
    "abc123hash": {"peer_host": "10.0.0.1", "peer_port": 5501, "size_bytes": 2359296, "nixl_agent_metadata_b64": "TklYTA..."},
    "def456hash": {"peer_host": "10.0.0.2", "peer_port": 5502, "size_bytes": 2359296, "nixl_agent_metadata_b64": "QWdlbnQ..."}
  },
  "kv_transfer_params": {"do_remote_decode": true, "do_remote_prefill": false},
  "max_output_tokens": 1,
  "store": false
}
```

#### Response

Identical to Option B.

---

### Optimization: avoid sending pixel data to prefill

With a renderer that emits `features.mm_metadata` (see vLLM
[#54659](https://github.com/vllm-project/vllm/pull/54659)), the coordinator omits
`kwargs_data` for an entry when `ec_transfer_params` covers that entry.

It applies when render returns the tensors and when the render step omits them (`mm_payload: none`; see [2.A](#response-with-mm_payload-none)): the coordinator takes each entry's `mm_metadata` from the render response when it carries one and rebuilds the rest from the metadata the encode response publishes in its EC descriptor, so prefill carries `features` with `mm_metadata` and `null` `kwargs_data` when every entry is covered, and `content_parts` with the client's media otherwise.

This applies to prefill legs that carry a `features` map: the completions and
generate wire formats. A chat-completions client reaches those legs when
`worker_format` is `tokens`, which routes prefill through
`/inference/v1/generate`. With the default `passthrough`, prefill forwards the
client body, which carries no `features`. A client calling `/inference/v1/generate`
directly runs no encode stage (see
[Generate Requests](#generate-requests-inferencev1generate)), so
`ec_transfer_params` stays empty and every entry falls back to `kwargs_data`.

`kwargs_data` mixes encoder tensors (`pixel_values`) with lightweight fields
(`image_grid_thw` and other `keep_on_cpu` / placeholder-metadata fields). Encode
already consumes the tensors and publishes embeddings through the EC connector.
Prefill only needs the metadata sibling plus `ec_transfer_params` to load those
embeddings. For large images the pixel tensors dominate payload size, so dropping
`kwargs_data` on prefill cuts coordinator-to-prefill traffic.

The choice is per entry: an entry whose hash has a matching descriptor in
`ec_transfer_params` and carries non-empty metadata ships `mm_metadata[i]`;
every other entry keeps `kwargs_data[i]`. Both fields are
always present in the prefill body with complementary nulls so vLLM's
per-item zip merge (`merge_mm_kwargs_items`) reconstructs each entry from
whichever side is non-null.

A single encode sub-request can return no descriptor for one image while
another image in the same batch is covered (`nixlEC.MergeEncodeResponse`
logs a warning and continues rather than failing the request). The per-entry
decision handles this: the covered entry takes the metadata path and the
uncovered entry keeps its pixel tensor. vLLM's `_require_ec_for_metadata_only`
is a request-level check and does not catch partial coverage, so the
reconciliation has to be coordinator-side.

The multimodal data each stage sends:

```text
Encode              = kwargs_data
Prefill (optimized) = mm_metadata[i] (covered entries) + ec_transfer_params
                   + kwargs_data[i] (uncovered entries), both arrays present
Prefill (fallback)  = kwargs_data + mm_metadata (all null)
```

**Coordinator behavior:**

1. **Render step** (`pkg/coordinator/steps/render.go`): parse optional
   `features.mm_metadata` from the render response (same per-modality item order
   as `mm_hashes` / `kwargs_data`) and store it on each `MultimodalEntry`.
2. **Encode step** (`pkg/coordinator/steps/encode.go`): unchanged; encode still
   sends full `kwargs_data`.
3. **Prefill step** (`pkg/coordinator/steps/prefill.go`): per entry, ship
   `mm_metadata[i]` with a null `kwargs_data[i]` when the entry has both an EC
   descriptor and render metadata; ship `kwargs_data[i]` with a null
   `mm_metadata[i]` otherwise. Both fields stay present so vLLM's per-item
   merge can reassemble each entry.

Example prefill features with mixed coverage (entry 0 covered, entry 1 not):

```json
"features": {
  "mm_hashes": {"image": ["abc123hash", "def456hash"]},
  "mm_placeholders": {"image": [{"offset": 1, "length": 3}, {"offset": 4, "length": 3}]},
  "kwargs_data": {"image": [null, "<base64-pixel-tensor-2>"]},
  "mm_metadata": {"image": ["<base64-metadata-only-msgpack-1>", null]}
}
```

vLLM rejects metadata-only entries without `ec_transfer_params`, so the
per-entry decision never sends `mm_metadata[i]` to a non-null slot without an
EC descriptor for `mm_hashes.image[i]`.

### Output (mutates RequestContext)

- `reqCtx.KVTransferParams` = `{"block_id": "block-999", "peer_host": "10.0.0.42", "peer_port": 7777}`

---

## Stage 6: decode

Forwards the original client request body (enriched with `kv_transfer_params` and per-image `uuid` fields) to the decode worker. Supports both streaming (SSE) and buffered responses.

### Request (/v1/chat/completions)

```
POST <gateway>/v1/chat/completions
Content-Type: application/json
X-Request-ID: <request_id>
x-llm-d-epp-profile: decode
```

```json
{
  "model": "llava-v1.5-7b",
  "stream": false,
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "Describe these images"},
        {
          "type": "image_url",
          "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ..."},
          "uuid": "abc123hash"
        },
        {
          "type": "image_url",
          "image_url": {"url": "data:image/jpeg;base64,iVBORw0K..."},
          "uuid": "def456hash"
        }
      ]
    }
  ],
  "kv_transfer_params": {
    "do_remote_decode": false,
    "do_remote_prefill": true,
    "remote_engine_id": "e95b1c63-2ba6-4f26-96d0-9338d40a2560",
    "remote_block_ids": [[1]],
    "remote_request_id": "generate-tokens-550e8400-e29b-41d4-a716-446655440000",
    "remote_host": "10.130.5.242",
    "remote_port": 5557,
    "tp_size": 2
  }
}
```

> [!NOTE]
> The `kv_transfer_params` fields are connector-dependent. The example above shows the NIXL format. The fields `remote_engine_id`, `remote_block_ids`, `remote_request_id`, `remote_host`, `remote_port`, and `tp_size` are returned by the prefill worker and forwarded verbatim to the decode worker. The coordinator adds `do_remote_decode: false` and `do_remote_prefill: true`. When the prefill response carries no `kv_transfer_params.remote_block_ids`, or the pipeline has no `prefill` step, the decode request carries an empty `kv_transfer_params` and the decode worker computes the prompt itself.

### Request (/v1/responses)

```
POST <gateway>/v1/responses
Content-Type: application/json
X-Request-ID: <request_id>
x-llm-d-epp-profile: decode
```

The `uuid` is stamped onto each `input_image` part, in the order the images were
collected:

```json
{
  "model": "llava-v1.5-7b",
  "stream": false,
  "input": [
    {
      "role": "user",
      "content": [
        {"type": "input_text", "text": "Describe these images"},
        {
          "type": "input_image",
          "image_url": "data:image/jpeg;base64,/9j/4AAQ...",
          "uuid": "abc123hash"
        },
        {
          "type": "input_image",
          "image_url": "data:image/png;base64,iVBORw0K...",
          "uuid": "def456hash"
        }
      ]
    }
  ],
  "kv_transfer_params": {
    "do_remote_decode": false,
    "do_remote_prefill": true,
    "remote_engine_id": "e95b1c63-2ba6-4f26-96d0-9338d40a2560",
    "remote_block_ids": [[1]],
    "remote_request_id": "generate-tokens-550e8400-e29b-41d4-a716-446655440000",
    "remote_host": "10.130.5.242",
    "remote_port": 5557,
    "tp_size": 2
  }
}
```

Decode is the real generation call, so no output cap is applied: `max_output_tokens`
and `stream` are whatever the client sent.

### Request (/v1/completions)

```
POST <gateway>/v1/completions
Content-Type: application/json
X-Request-ID: <request_id>
x-llm-d-epp-profile: decode
```

```json
{
  "model": "llava-v1.5-7b",
  "stream": false,
  "prompt": [1, 2345, 6789, 101, 202, 303],
  "kv_transfer_params": {
    "do_remote_decode": false,
    "do_remote_prefill": true,
    "remote_engine_id": "e95b1c63-2ba6-4f26-96d0-9338d40a2560",
    "remote_block_ids": [[1]],
    "remote_request_id": "generate-tokens-550e8400-e29b-41d4-a716-446655440000",
    "remote_host": "10.130.5.242",
    "remote_port": 5557,
    "tp_size": 2
  }
}
```

**Notes:**
- For `/v1/chat/completions`: the original request body is preserved, apart from the `kv_transfer_params` and `uuid` fields described below
- For `/v1/completions`: the original text `prompt` is replaced with the `token_ids` array from the render response when the render step exists, except for the `echo`/`suffix` cases in [2.B](#2b-v1completionsrender)
- `uuid` is added to each `image_url` content part (value is the mm_hash from the render step) for multimodal cache lookup
- `image_url` retains the original base64 data URI from the replace-media-urls step so the decode worker can process images and produce the correct token sequence (matching what prefill computed)
- `kv_transfer_params` is injected at the top level of the request body for all three endpoints (`/v1/chat/completions`, `/v1/completions`, and `/inference/v1/generate`)
- `do_remote_decode: false, do_remote_prefill: true` is added by the coordinator to signal the decode worker to fetch KV from the remote prefill worker
- The `x-llm-d-epp-profile: decode` header is used for routing (replaces the old `/decode/` path prefix)

### Response (non-streaming)

Standard OpenAI chat completion response, proxied directly to the client:

```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "The first image shows a sunset over the ocean..."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 580,
    "completion_tokens": 45,
    "total_tokens": 625
  }
}
```

### Response (streaming, `"stream": true`)

Server-Sent Events stream, proxied directly to the client:

```
data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"The"},"finish_reason":null}]}

data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":" first"},"finish_reason":null}]}

data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":" image"},"finish_reason":null}]}

...

data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]

```

---

## x-llm-d-epp-profile Header and Routing

The coordinator uses the `x-llm-d-epp-profile` HTTP header to identify the pipeline stage of each request sent to workers through the Inference Gateway. The gateway forwards the request to the EPP, which reads the header to run the matching scheduling profile and pick the correct pod.

| Stage             | x-llm-d-epp-profile Header Value | Request Path              |
|-------------------|----------------------|---------------------------|
| Encode            | `encode`             | `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, or `/inference/v1/generate` |
| Prefill           | `prefill`            | `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, or `/inference/v1/generate` |
| Decode            | `decode`             | `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, or `/inference/v1/generate` |
| Conditional-Decode| `decode`             | `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, or `/inference/v1/generate` |

For encode and prefill, the request path matches the user's original endpoint when `worker_format` is `passthrough`, or `/inference/v1/generate` when `worker_format` is `tokens`. Decode and conditional-decode always forward on the client's original path regardless of `worker_format`.

---

## Request Format Configuration

The `worker_format` setting (`pipeline.worker_format`, environment variable: `COORDINATOR_PIPELINE_WORKER_FORMAT`, default: `passthrough`) controls how the encode and prefill steps construct requests. The `tokens` value requires a `render` step in the pipeline because `render` produces the token IDs that the generate format sends.

- **`worker_format: passthrough` (default):** Forward on the client's original request path and body format (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`).
- **`worker_format: tokens`:** Rewrite requests to the internal generate format (`/inference/v1/generate`) with `token_ids` and `features` (including `kwargs_data`) in the body.

The legacy boolean key `use_openai_format` (`true` maps to `passthrough`, `false` maps to `tokens`) is deprecated and remains accepted as a compatibility alias.

A `/inference/v1/generate` client request always uses the generate wire format regardless of `worker_format`. The inbound path already carries token IDs.

| User's original path | Encode format | Prefill format | Decode format |
|---------------------|---------------|----------------|---------------|
| `/v1/chat/completions` | Per-image body | Original body + `ec_transfer_params` + `kv_transfer_params` | Original body + `kv_transfer_params` + per-image `uuid` |
| `/v1/completions` | N/A (no images) | `{"prompt": [...], "max_tokens": 1, "kv_transfer_params": {...}, ...}` | `{"prompt": [...], "kv_transfer_params": {...}, ...}` (keeps text `prompt` for `echo`/`suffix`; see [2.B](#2b-v1completionsrender)) |
| `/inference/v1/generate` | N/A (skipped; prefill encodes inline from `kwargs_data`) | `token_ids` + `features` (incl. `kwargs_data`) + `kv_transfer_params` | `token_ids` + `kv_transfer_params` |

When `worker_format: tokens`:

| Stage | Format |
|-------|--------|
| Encode | `{"model": "...", "token_ids": [...], "features": {..., "kwargs_data": ...}, "sampling_params": {...}}` |
| Prefill | `{"request_id": "...", "model": "...", "token_ids": [...], "features": {..., "kwargs_data": ...}, ...}` |

Note: Encode is never called for `/v1/completions` requests because completions do not support images. Encode is also skipped when the user's original path is `/inference/v1/generate`: the prefill worker encodes inline from `kwargs_data`, so no encode request is sent and prefill carries no `ec_transfer_params` (see [Generate Requests](#generate-requests-inferencev1generate)).

---

## Completions Requests (/v1/completions)

Requests to `/v1/completions` follow a simplified pipeline:

1. **replace-media-urls**: skipped (completions cannot contain multimedia content)
2. **render**: skipped if `prompt` is already a token array (array of integers); otherwise runs to tokenize the text prompt
3. **conditional-decode**: runs normally (with `x-llm-d-epp-profile: decode` header)
4. **encode**: skipped (no images)
5. **prefill**: sends request with `prompt` field containing the token array
6. **decode**: sends request with `prompt` field containing the token array (or the original text `prompt` for `echo`/`suffix`; see [2.B](#2b-v1completionsrender)) + `kv_transfer_params`

---

## Responses Requests (/v1/responses)

A `/v1/responses` request runs the same pipeline and the same step sequence as
`/v1/chat/completions`. Every stage picks the field to walk from the request
path, so a chat-completions request carrying a stray `input` array is still
treated as chat completions. The differences:

| Concern | `/v1/chat/completions` | `/v1/responses` |
| :---- | :---- | :---- |
| Prompt field | `messages` | `input` |
| Text part | `{"type": "text", "text": ...}` | `{"type": "input_text", "text": ...}` |
| Image part | `{"type": "image_url", "image_url": {"url": ...}}` | `{"type": "input_image", "image_url": "..."}` |
| Image detail | nested in `image_url` | `detail`, a sibling of `image_url` |
| Audio / video parts | `audio_url`, `video_url`, `input_audio` | none; see below |
| Part arrays walked | `content` | `content`, and `output` on a `function_call_output` |
| Output cap | `max_tokens`, `max_completion_tokens` | `max_output_tokens` |
| Render endpoint | `/v1/chat/completions/render` | `/v1/responses/render` |
| Capped sub-requests | `stream: false` | `stream: false`, `store: false` |

An `input` item holds its parts under `content`, except a `function_call_output`,
which holds them under `output`. Every stage walks both arrays, since vLLM
forwards the `output` array as a tool message's content, so an image in it
reaches the model like any other part.

The Responses input content union is `input_text` / `input_image` / `input_file`,
so a Responses request carrying `image_url`, `audio_url`, `video_url` or
`input_audio` is refused by the model server. The pipeline does not pre-empt
that: `reqcommon.PartModality` answers by part type alone, so those parts are
collected, downloaded and primed on either API. That rule has one
implementation, `pkg/common/request/modality.go`, which every coordinator and
sidecar stage calls rather than carrying its own copy.

Per stage:

1. **replace-media-urls**: walks `input` for media parts and inlines each URL as a data URI; a request the model server accepts carries `input_image` (see [Stage 1](#stage-1-replace-media-urls))
2. **render**: posts to `/v1/responses/render`; same response shape as chat completions (see [2.D](#2d-v1responsesrender))
3. **conditional-decode**: forwards the body unchanged to `/v1/responses`
4. **encode**: one `/v1/responses` sub-request per image, each carrying a single `input_image` part (see [Option C](#option-c-v1responses))
5. **prefill**: the client body plus `ec_transfer_params` and `kv_transfer_params`, capped to one output token
6. **decode**: the client body with a `uuid` on each `input_image` part, plus `kv_transfer_params`, uncapped

Requests that depend on state the router does not keep are rejected with 400
before the pipeline runs, naming the offending field: `previous_response_id` and
`conversation` reference a prior turn, `background` asks for an async job the
router cannot poll, and a `file_id` content reference names a file the router
never stored.

`store` is accepted rather than rejected, since it asks the worker to retain a
response object rather than to resolve one the router never kept. The synthetic
encode and prefill legs pin it to `false`; the decode leg forwards the client's
value. A worker retains a response only where response storage is enabled on it,
and otherwise clears the field, so a default deployment retains nothing. Where
it is enabled, the retained object is unreachable, since `previous_response_id`
and `conversation` are rejected.

When `worker_format` is `tokens`, the encode and prefill steps collapse to the
internal `/inference/v1/generate` tokens-in format the same way chat completions
do (see [Request Format Configuration](#request-format-configuration)).

---

## Messages Requests (/v1/messages)

A `/v1/messages` (Anthropic Messages API) request runs the same pipeline and the
same step sequence as `/v1/chat/completions`. vLLM's Anthropic endpoint
converts each request to a chat completion and accepts `kv_transfer_params` and
`ec_transfer_params`, so every stage sends a Messages body. The differences:

| Concern | `/v1/chat/completions` | `/v1/messages` |
| :---- | :---- | :---- |
| Prompt field | `messages` | `messages`, with the system prompt in a top-level `system` field |
| Image part | `{"type": "image_url", "image_url": {"url": ...}}` | `{"type": "image", "source": {...}}`, a `url` or `base64` source |
| Part arrays walked | `content` | `content`, and the `content` of each `tool_result` in a user turn |
| Output cap | `max_tokens`, `max_completion_tokens` | `max_tokens` |
| Render endpoint | `/v1/chat/completions/render` | `/v1/messages/render` |
| Image `uuid` on decode | stamped | none |
| Coordinator error envelope | `{"error": {"message": ..., "type": ..., "code": ...}}` | `{"type": "error", "error": {"type": ..., "message": ...}}` |

The images follow vLLM's Anthropic conversion, since render pairs its hashes
with images by position: within a user turn, the images in its `tool_result`
blocks come first, in order, then the turn's own image blocks. A system turn
keeps only its text, and an assistant turn's `tool_result` becomes text, so
neither carries an image.

The coordinator rejects no block type itself. vLLM's Anthropic endpoint
defines no `document` block, so a request that carries one fails validation at
the first stage that sends the client's messages to vLLM (render, when the
pipeline has it), and the coordinator answers 400. vLLM answers a validation
failure with the OpenAI error envelope, because it builds the Anthropic
envelope only for errors raised inside its `/v1/messages` handler. The
coordinator answers in the Anthropic envelope, so a client that calls vLLM
directly gets the same 400 with a different body.

Per stage:

1. **replace-media-urls**: walks `messages` for `image` blocks. A `url` source is downloaded and rewritten to a `url` source carrying a data URI; a `base64` source is read in place. A source with no data, such as a Files API reference, is rejected with 400.
2. **render**: posts to `/v1/messages/render`; same response shape as chat completions (see [2.E](#2e-v1messagesrender))
3. **conditional-decode**: forwards the body unchanged to `/v1/messages`
4. **encode**: one `/v1/messages` sub-request per image, each carrying a single `image` block (see [Option D](#option-d-v1messages))
5. **prefill**: the client body plus `ec_transfer_params` and `kv_transfer_params`, capped to one output token. A `thinking` of type `enabled` is dropped from the capped body, as on every single-token leg: its `budget_tokens` cannot sit below a cap of 1, and vLLM applies an enabled thinking only as a sampling budget, so the prefilled prompt is the one the decode leg sends. A `disabled` thinking stays.
6. **decode**: the client body plus `kv_transfer_params`, uncapped. An Anthropic image block has no `uuid` field, so the decode worker hashes each image itself.

`/v1/messages/count_tokens` is not a pipeline route; it passes through to the
gateway.

When `worker_format` is `tokens`, the encode and prefill steps collapse to the
internal `/inference/v1/generate` tokens-in format the same way chat completions
do (see [Request Format Configuration](#request-format-configuration)).

---

## Text-Only Requests (no media, /v1/chat/completions)

When a `/v1/chat/completions` request contains no media parts (`image_url`, `audio_url`, `video_url`, or `input_audio`):
- `replace-media-urls`: no-op (no downloads, no multimodal entries)
- `render`: always runs -- tokenizes the prompt and returns `token_ids` (features will be empty)
- `encode`: skipped (`MultimodalEntries` is empty)
- `prefill`: sends request with the original body + `kv_transfer_params`
- `decode`: sends request with the original body + `kv_transfer_params`

---

## Generate Requests (/inference/v1/generate)

A `/inference/v1/generate` client request is already tokenized (`token_ids` in the body), optionally with multimodal `features` and/or raw `content_parts`.

With `worker_protocol: http`, every worker leg uses the generate wire format, and transfer params are injected at the top level of the request body (see [Request Format Configuration](#request-format-configuration)):

1. **replace-media-urls**: no-op (no `messages` array to walk; media arrives as `kwargs_data` tensors in `features`, keyed by `mm_hashes`, or as raw `content_parts`)
2. **render**: no upstream call -- parses `token_ids` and `features` from the body, validates `sampling_params` and placeholder bounds, and populates `TokenIDs` + `MultimodalEntries` (see [2.C](#2c-inferencev1generate))
3. **conditional-decode**: forwards the original multimodal prompt (`token_ids` plus `features` and/or `content_parts`) to `/inference/v1/generate` with `x-llm-d-epp-profile: decode` and `Prefer: if-available`
4. **encode**: skipped entirely. We choose not to use encoder disaggregation (a separate encode stage that produces embeddings and hands them to prefill via EC handoff) for `/inference/v1/generate` due to [vllm-project/vllm#46722](https://github.com/vllm-project/vllm/issues/46722). Instead the prefill worker runs the vision encoder inline from `kwargs_data`, so there is no encode fan-out and no EC handoff, and the preprocessed pixel tensor is shipped once (to prefill) instead of twice (to a separate encoder and then to prefill). That remaining copy still carries the full preprocessed tensor; shrinking it by sending the raw image for prefill to preprocess is proposed in the same issue
5. **prefill**: HTTP prefill preserves the client's `token_ids` and raw `features`. When `content_parts` is present, it also copies `content_parts`, `mm_processor_kwargs`, and `media_io_kwargs`. It adds `kv_transfer_params` at the top level. No `ec_transfer_params` is sent, since encode did not run. When `features` and `content_parts` coexist, current vLLM requires the raw placeholders to occur after the final feature range. Mixed compatibility applies only to HTTP workers
6. **decode**: forwards the original multimodal prompt (`token_ids` plus `features` and/or `content_parts`) with `kv_transfer_params` at the top level

With `worker_protocol: grpc`, the coordinator converts the HTTP Generate input to a vLLM protobuf `GenerateRequest`; the adapter rejects a request that contains both `features` and `content_parts`. `RenderStep` skips gRPC requests. A media request can run one gRPC encode leg, whose response can provide a prepared prompt, EC descriptors, or both. The gRPC prefill and decode legs frame the original protobuf request with the prepared prompt and EC or KV transfer options when applicable.
