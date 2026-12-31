# Disaggregated Profile Handler, PreRequest, and Decider Plugins

Plugins for disaggregated inference scheduling: a profile handler that selects the active stages: EPD (no disaggregation), P/D (Prefill/Decode), E/P/D (Encode/Prefill/Decode), or E/PD (Encode/Prefill-Decode), legacy headers handlers (deprecated) kept for backward compatibility, and decider plugins that control whether each disaggregation stage runs per request.

## Contents

- [Profile Handlers](#profile-handlers)
  - [DisaggProfileHandler](#disaggprofilehandler)
- [Decider Plugins](#decider-plugins)
  - [PrefixBasedPDDecider](#prefixbasedpddecider)
  - [AlwaysDisaggPDDecider](#alwaysdisaggpddecider)
  - [NixlHealthPDDecider](#nixlhealthpddecider)
  - [AlwaysDisaggMultimodalDecider](#alwaysdisaggmultimodaldecider)
  - [KVCompatPDDecider](#kvcompatpddecider)
- [Filter Plugins](#filter-plugins)
  - [KVCompatFilter](#kvcompatfilter)
  - [ECCompatFilter](#eccompatfilter)

---

## Profile Handlers

### DisaggProfileHandler

**Type:** `disagg-profile-handler`
**Interfaces**: `scheduling.ProfileHandler`

Orchestrates up to three scheduling stages per request — decode (always), and optionally encode and prefill — based on which decider plugins are configured.

#### What it does

Runs each scheduling stage in sequence and assembles the final result from all stages that ran.

1. Run the decode profile (always).
2. If an encode decider is configured and approves the request, run the encode profile.
3. If a prefill decider is configured and approves the request, run the prefill profile.
4. Return the assembled scheduling result with decode as the primary profile.

The prefill profile runs only for a request whose path is one of the inference API paths the sidecar serves (see [Inference API Routing](../../../../../../../docs/api-routing.md)). The sidecar forwards any other request, such as `/v1/embeddings`, to its decoder, so the handler schedules it decode-only in either stage order without consulting the prefill decider.

#### How It Works

The handler is invoked repeatedly by the framework until all stages are complete. Each optional stage is gated by a decider: if the decider returns false for a request, the stage is marked as skipped so the handler doesn't revisit it on the next invocation. If the decode stage finds no suitable endpoint, all remaining stages are skipped and the request fails.

#### Inputs consumed

- `PrefixCacheMatchInfo` — endpoint attribute read by the configured prefill decider (e.g. `prefix-based-pd-decider`) when deciding whether to run the prefill stage. The decider selects which prefix producer it reads, and the handler declares that same key as its data-layer dependency.

#### Configuration

##### Parameters
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `stageOrder` | `string` | No | `"decode-first"` | Order of the stages: `decode-first` runs decode, then encode, then prefill, and the prefill decider inspects the picked decode endpoint. `prefill-first` runs prefill, then encode, then decode, runs prefill for every request on a P/D route when the prefill profile is configured (other routes run decode only), and does not accept a prefill decider. |
| `profiles.decode` | `string` | No | `"decode"` | Name of the decode scheduling profile. An explicit name must match a configured scheduling profile. |
| `profiles.prefill` | `string` | No | `"prefill"` | Name of the prefill scheduling profile. An explicit name must match a configured scheduling profile. |
| `profiles.encode` | `string` | No | `"encode"` | Name of the encode scheduling profile. An explicit name must match a configured scheduling profile. |
| `deciders.prefill` | `string` | No | — | Name of the prefill decider plugin. When set, enables P/D disaggregation (`decode-first` only). |
| `deciders.encode` | `string` | No | — | Name of the encode decider plugin. When set, enables E disaggregation. |
| `reportPrefillRank` | `bool` | No | `false` | Send the prefill endpoint `RankIndex` in `x-llm-d-prefiller-data-parallel-rank` even when `RankByHeader` is false. Set to `true` for multi-port SGLang prefill pools so the sidecar sets `disagg_prefill_dp_rank` on both legs. |

##### Example

Decode-only (no disaggregation):
```yaml
plugins:
  - type: disagg-profile-handler
```

P/D disaggregation:
```yaml
plugins:
  - type: disagg-profile-handler
    parameters:
      deciders:
        prefill: prefix-based-pd-decider
```

E/P/D disaggregation:
```yaml
plugins:
  - type: disagg-profile-handler
    parameters:
      deciders:
        prefill: prefix-based-pd-decider
        encode: always-disagg-multimodal-decider
```

#### Limitations

- Without a configured decider, the corresponding stage is disabled for all requests — this is a static decision at startup, not per-request.
- The names in `deciders.prefill` and `deciders.encode` must match plugin names declared earlier in the same configuration.
- When using P/D disaggregation, a `PrefixCachePlugin` must be configured in the prefill and decode scheduling profiles.

---

## Decider Plugins

### PrefixBasedPDDecider

**Type:** `prefix-based-pd-decider`

Decides per-request whether P/D disaggregation should run, based on prompt length and how much of the prompt is already cached on the selected decode pod.

#### What it does

Compares the uncached portion of the request prompt against a configurable threshold, triggering P/D disaggregation only when the uncached suffix is long enough to justify the overhead. A separate minimum prompt-length gate can skip short prompts before the prefix cache is even consulted.

1. If vLLM would compute the whole prompt on the decode endpoint (see below), return false.
2. If `nonCachedTokens` is `0`, return false (the decider is disabled).
3. Read the prompt token count as `request.Body.TokenizedPrompt.TokenCount()`.
4. If `promptTokens` is set and the prompt is shorter than it, return false.
5. Read `PrefixCacheMatchInfo` from the decode endpoint attributes.
6. Compute uncached suffix length.
7. Return true (disaggregate) if uncached tokens ≥ `nonCachedTokens`.

With `prefillBusyTokens` set, it is asked once more after the prefill profile has picked an endpoint. If that endpoint has at least `prefillBusyTokens` tokens in flight, the decode endpoint prefills the request, unless its KV cache utilization has reached `decodeKVCacheUtilThreshold` or its latest metrics scrape did not report it. Between two scrapes a burst can push the decode endpoint past the threshold.

Only the endpoint the prefill profile picked is checked. Give that profile a load-aware scorer such as `token-load-scorer`; with prefix affinity alone, requests move to the decode endpoint while other prefill endpoints are idle.

#### How It Works

The prompt token count is `request.Body.TokenizedPrompt.TokenCount()`, populated by a `token-producer` — auto-created with the tokenizer-free `estimate` backend when none is configured. `promptTokens` gates on this count directly: prompts shorter than it never disaggregate, regardless of cache state. Prefix cache state is read from the `PrefixCacheMatchInfo` attribute on the decode endpoint, from the prefix producer selected by `prefixMatchInfoProducerName` (the approximate-prefix producer by default). If the attribute is absent or malformed, disaggregation is skipped. Setting `nonCachedTokens: 0` disables the decider entirely (always returns false).

vLLM does not load KV through its KV connector for a request that asks for prompt logprobs. It computes the whole prompt on the decode endpoint, so a prefill leg would be wasted. The decider returns false for these requests:

- Completions or Chat Completions with `prompt_logprobs` set
- Completions with `echo: true` and `logprobs` set
- non-streaming Chat Completions with `echo: true` (vLLM derives `prompt_logprobs` from `top_logprobs`, which defaults to 0). vLLM's Python frontend derives it for a streaming request too. Its Rust frontend (`VLLM_USE_RUST_FRONTEND`) does not and loads the transferred KV, so a streaming `echo` request keeps P/D.
- `/inference/v1/generate` whose `sampling_params` sets `prompt_logprobs`, `prompt_logprob_token_ids`, or `skip_reading_prefix_cache: true`

#### Inputs consumed

- `PrefixCacheMatchInfo` — endpoint attribute from the prefix producer named by `prefixMatchInfoProducerName` (approximate by default), read from the decode endpoint.
- `request.Body.TokenizedPrompt` — token data from a `token-producer` plugin; `TokenCount()` is the prompt token count.
- `InFlightLoad` — endpoint attribute from the producer named by `inFlightLoadProducerName`, read from the prefill endpoint when `prefillBusyTokens` is set. The default producer is created when the configuration has none.
- KV cache utilization of the decode endpoint, from the `core-metrics-extractor`, when `decodeKVCacheUtilThreshold` is set.

#### Configuration

##### Parameters
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `nonCachedTokens` | `int` | No | `0` | Uncached token threshold above which P/D disaggregation is triggered. `0` disables the decider. |
| `promptTokens` | `int` | No | `0` | Minimum prompt token count required before disaggregation is considered. Prompts shorter than this never disaggregate. `0` disables this gate. |
| `prefixMatchInfoProducerName` | `string` | No | `approx-prefix-cache-producer` | Prefix-cache producer instance whose `PrefixCacheMatchInfo` the decider reads. A named producer other than the default must be present in the configuration. |
| `prefillBusyTokens` | `int` | No | `0` | Tokens in flight at which the picked prefill endpoint counts as busy, so that the decode endpoint prefills the request. `0` disables this check. |
| `decodeKVCacheUtilThreshold` | `float` | No | `0` | KV cache utilization of the decode endpoint, between 0 and 1, from which the prefill stays on a busy prefill endpoint. Needs `prefillBusyTokens`. `0` sets no limit. |
| `inFlightLoadProducerName` | `string` | No | `inflight-load-producer` | In-flight load producer instance whose `InFlightLoad` is compared with `prefillBusyTokens`. |

##### Example
```yaml
plugins:
  - type: token-producer
    parameters:
      modelName: model-name
  - type: precise-prefix-cache-producer
  - type: prefix-based-pd-decider
    parameters:
      nonCachedTokens: 512
      promptTokens: 1024
      prefixMatchInfoProducerName: precise-prefix-cache-producer
  - type: disagg-profile-handler
    parameters:
      deciders:
        prefill: prefix-based-pd-decider
```

#### Limitations

- `nonCachedTokens: 0` disables disaggregation entirely (the decider always returns false).
- `promptTokens` gates on total prompt length, not on the uncached suffix; it only ever rules out short prompts, never overrides the `nonCachedTokens` check.
- A `token-producer` populates `TokenizedPrompt`; when none is configured the framework auto-creates one with the `estimate` backend, so disaggregation works without extra setup.
- Requires `PrefixCacheMatchInfo` on the decode endpoint; if absent, disaggregation is skipped with an error log.
- `prefillBusyTokens` acts only when the plugin is a `disagg-profile-handler` decider. The answer to `Prefer: if-available` requests does not depend on it.

---

### AlwaysDisaggPDDecider

**Type:** `always-disagg-pd-decider`

Unconditionally approves P/D disaggregation for every request, regardless of cache state or prompt length.

#### What it does

Returns true for every request. Useful for testing or environments where P/D disaggregation should always run.

#### Inputs consumed

None — ignores request content and endpoint state.

#### Configuration

##### Parameters

None.

---

### NixlHealthPDDecider

**Type:** `nixl-health-pd-decider`

Declines P/D disaggregation for a period for a decode endpoint whose engine reports failed NIXL KV cache transfers at or above a threshold within a window. For every other decode endpoint it returns the decision of the PD decider it wraps.

#### What it does

1. Read the `NixlFailedTransfers` attribute from the decode endpoint. If the endpoint does not report it, return the wrapped decider's decision.
2. If the endpoint is in a decline period, return false. The decode endpoint serves the request without remote prefill.
3. Record the increase of the counter since the previous evaluation of the endpoint.
4. If the increases recorded within `window` add up to `failedTransfersThreshold` or more, start a decline period and return false.
5. Otherwise return the wrapped decider's decision.

#### How It Works

vLLM increments `vllm:nixl_num_failed_transfers_total` on the engine that pulls the KV cache, which in P/D is the decode engine. The built-in `vllm` engine config of the `core-metrics-extractor` stores the counter as the `NixlFailedTransfers` endpoint attribute when the engine runs with the NixlConnector.

The counter is cumulative. The decider records increases at the times it evaluates the endpoint, so failures counted before its first evaluation of an endpoint do not count toward the threshold.

A decline takes the same path as a wrapped decider returning false, so the request completes on the decode endpoint instead of failing the way a required prefill stage with no endpoint does. The first decline lasts `declineDuration`. A decline that starts within `window` after the previous one ended lasts one `declineDuration` longer than it, up to `maxDeclineDuration`, so a link that stays broken is probed less often. A decline that starts later lasts `declineDuration` again.

While declining, the decode endpoint makes no NIXL transfers for requests this decider routes, so an increase of the counter seen during a decline, or at the evaluation that ends it, comes from transfers that started before it and is not recorded. A decrease of the counter means the engine restarted: it ends the decline and clears the recorded failures and the decline length. The history of an endpoint that is not evaluated for one `window`, and whose last decline ended more than one `window` ago, is dropped.

The plugin logs at the default level when a decline starts and when remote prefill resumes, and counts declined requests in `llm_d_epp_nixl_health_prefill_declined_total`. An evaluation that finds the counter unchanged takes a read lock and does not allocate.

#### Inputs consumed

- `NixlFailedTransfers`: optional endpoint attribute from the `core-metrics-extractor`, read from the decode endpoint.
- Whatever the wrapped decider consumes.

#### Configuration

##### Parameters
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `decider` | `string` | Yes | | Name of the PD decider whose decision applies to decode endpoints that are not declining. It must be declared in the same configuration. |
| `failedTransfersThreshold` | `int` | No | `5` | Failed NIXL transfers within `window` that start a decline. Must be positive. |
| `window` | `duration` | No | `1m` | Period over which failed transfers are counted, and within which a decline that follows the previous one lasts longer. Must be positive. |
| `declineDuration` | `duration` | No | `30s` | Length of the first decline, and the step by which consecutive declines grow. Must be positive. |
| `maxDeclineDuration` | `duration` | No | `5m` | Upper bound on the length of a decline. Must be at least `declineDuration`. |

##### Example
```yaml
plugins:
  - type: prefix-based-pd-decider
    parameters:
      nonCachedTokens: 512
  - type: nixl-health-pd-decider
    parameters:
      decider: prefix-based-pd-decider
      failedTransfersThreshold: 5
      window: 1m
      declineDuration: 30s
      maxDeclineDuration: 5m
  - type: disagg-profile-handler
    parameters:
      deciders:
        prefill: nixl-health-pd-decider
```

#### Limitations

- The plugin is Alpha, so the EPP must run with `--allow-experimental-plugins`.
- The disagg profile handler accepts a prefill decider only in the `decode-first` stage order.
- The counter does not identify the prefill endpoint of a failed transfer. With several prefill endpoints, failures with one of them decline P/D for the decode endpoint with all of them.
- The decider runs after the decode endpoint is picked, so a declined request is served decode-only on that endpoint and is not moved to another decode endpoint.
- vLLM counts failed transfers, and one request can count more than one.
- A transfer that hangs, for example on a network path that drops packets, does not increase the counter, so the decider does not decline P/D for it.
- Increases are recorded when the decider evaluates the endpoint, so an endpoint that receives fewer requests within `window` than `failedTransfersThreshold` cannot reach the threshold.
- The attribute holds the counter as of the last metrics scrape of the endpoint.
- Each EPP replica keeps its own history and decline periods.

---

### AlwaysDisaggMultimodalDecider

**Type:** `always-disagg-multimodal-decider`

Approves encode disaggregation for requests that contain multimodal content (images, audio, video); passes text-only requests through without disaggregation.

#### What it does

Inspects the chat completions message content blocks for `image_url`, `video_url`, or `input_audio` types and returns true when any such block is found.

#### Inputs consumed

- Request body (`ChatCompletions.Messages`) — inspected for multimodal content blocks.

#### Configuration

##### Parameters

None.

---

### KVCompatPDDecider

**Type:** `kv-compat-pd-decider` (Alpha)

Declines P/D disaggregation when no prefill endpoint can exchange KV with the selected decode endpoint, and otherwise returns the answer of another decider.

#### What it does

Two vLLM instances exchange KV over NIXL only when their handshake compatibility hash matches. The hash covers the vLLM version, model, dtypes, KV cache layout and attention backend, so two GPU generations can differ even with the same model. When the hashes differ, the decode instance rejects every transfer from that prefill instance and the request fails.

Each endpoint carries a compatibility key in a label (`llm-d.ai/kv-compat-key` by default), set by the compat labeler in #4037/#4038 or by any deployment tool that patches the label. Endpoints with equal keys can exchange KV. A decode endpoint also accepts a prefill key that is listed in `approvedPairs`, or for which it carries the label `<acceptLabelPrefix><prefillKey>=true`.

1. If no endpoint in the pool carries a key, ask the wrapped decider.
2. If the decode endpoint has no key, return false.
3. If a prefill-capable endpoint exists whose key the decode endpoint accepts, ask the wrapped decider.
4. Otherwise return false, so the request is served decode-only. Set `rejectOnIncompatible: true` for strict P/D deployments where decode pods cannot run prefill; the decider forces disaggregation instead, and the prefill profile returns an explicit error. `rejectOnIncompatible` requires `kv-compat-filter` in the prefill profile; without the filter, forced disaggregation picks any prefill endpoint, including an incompatible one.

The decider counts all prefill-capable endpoints in the pool, not the subset that survives other filters in the prefill profile. A compatible endpoint that is removed by a later filter (load, resource limits) can cause the prefill profile to produce no result even though the decider allowed disaggregation. This is a general property of the plugin pipeline: no decider can predict what downstream filters will remove.

#### How It Works

The decider keeps a count of prefill-capable endpoints per key, updated from endpoint lifecycle events, so a decision reads a few map entries and does not scan the pool. Use it together with `kv-compat-filter` in the prefill profile, so the prefill profile picks one of the compatible endpoints.

#### Inputs consumed

- Endpoint labels: `llm-d.ai/role`, the key label and the accept labels, from endpoint lifecycle events and from the decode endpoint.
- Whatever the wrapped decider consumes.

#### Configuration

##### Parameters
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `decider` | `string` | Yes | | Name of the prefill decider asked when a compatible prefill endpoint exists. |
| `keyLabel` | `string` | No | `llm-d.ai/kv-compat-key` | Endpoint label holding the compatibility key. |
| `acceptLabelPrefix` | `string` | No | `accept.kv-compat.llm-d.ai/` | Prefix of the decode endpoint labels that accept another prefill key. `-` disables these labels. |
| `approvedPairs` | `[]string` | No | | `prefillKey->decodeKey` pairs that may exchange KV although their keys differ, in that direction only. |

##### Example
```yaml
plugins:
  - type: prefix-based-pd-decider
    parameters:
      nonCachedTokens: 512
  - type: kv-compat-pd-decider
    parameters:
      decider: prefix-based-pd-decider
  - type: kv-compat-filter
    parameters:
      decider: kv-compat-pd-decider
  - type: disagg-profile-handler
    parameters:
      deciders:
        prefill: kv-compat-pd-decider
schedulingProfiles:
  - name: prefill
    plugins:
      - pluginRef: prefill-filter
      - pluginRef: kv-compat-filter
      - pluginRef: max-score-picker
  - name: decode
    plugins:
      - pluginRef: decode-filter
      - pluginRef: max-score-picker
```

#### Limitations

- The key is only as accurate as the settings it is computed from. An endpoint labelled with the wrong key can still be paired with an incompatible one.
- Once any endpoint carries a key, an endpoint without one is never paired.
- Declined requests are counted in `llm_d_epp_kv_compat_prefill_declined_total`.

---

## Filter Plugins

### KVCompatFilter

**Type:** `kv-compat-filter` (Alpha)

Keeps the prefill candidates that can exchange KV with the decode endpoint picked earlier in the cycle, using the rule of a `kv-compat-pd-decider`.

#### What it does

Reads the decode endpoint that `disagg-profile-handler` publishes before it runs the prefill profile, and keeps the candidates whose key the decode endpoint accepts. When no decode endpoint was published, or no endpoint carries a key, it keeps every candidate. It never keeps an incompatible candidate, so an empty result means no candidate can take the KV.

#### Inputs consumed

- The decode endpoint published by `disagg-profile-handler` (optional).
- Labels of the candidate and decode endpoints.

#### Configuration

##### Parameters
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `decider` | `string` | Yes | | Name of the `kv-compat-pd-decider` whose rule the filter applies. |

### ECCompatFilter

**Type:** `ec-compat-filter` (Alpha)

Keeps the candidates that can exchange encoder cache with the endpoints picked earlier in the cycle, so a request does not pair an encode endpoint with an endpoint that cannot read its encoder cache, for example during a rollout of the encode pool.

#### What it does

Each endpoint carries a [`Compat`](../../../datalayer/attribute/compat/README.md) attribute, which holds its encoder-cache compatibility key and the keys it accepts. [`compat-extractor`](../../../datalayer/extractor/compat/README.md) sets the attribute from pod labels. An endpoint can read the encoder cache of an encode endpoint when their keys are equal, or when the reading endpoint accepts the key of the encode endpoint.

The filter reads the endpoints that `disagg-profile-handler` publishes for the profile it runs in:

| Profile | Published endpoints | Candidates kept |
|---------|---------------------|-----------------|
| Profile of the stage that reads the encoder cache, when it runs after encode | The encode picks | Candidates that can read the encoder cache of every encode pick. |
| Encode, when the reading endpoint is already picked | The reading endpoint | Encode candidates whose encoder cache the reading endpoint can read. |
| Encode in `decode-first` order | The decode pick | Encode candidates whose encoder cache the decode pick can read. |

The prefill pick reads the encoder cache when a prefill stage runs, and the decode pick reads it otherwise. The handler selects the reader for each request: a request without a P/D route skips the prefill stage, so in E/P/D the decode pick reads the encoder cache for that request. Add the filter to each profile that can hold the reader or the encoder:

| Stage order | Deployment | Profile for the filter |
|-------------|------------|------------------------|
| `decode-first` | E/P/D | `encode` and `prefill` |
| `decode-first` | E/PD | `encode` |
| `prefill-first` | E/P/D | `encode` and `decode` |
| `prefill-first` | E/PD | `decode` |

When no endpoints were published, the filter keeps every candidate. When no endpoint in the pool carries a key, it also keeps every candidate, so a deployment without the labels is not affected. Once an endpoint in the pool carries a key, an endpoint without a key is incompatible with every other endpoint, as in `kv-compat-filter`. The filter never keeps an incompatible candidate, so an empty result means no candidate can exchange encoder cache with the published endpoints.

#### Inputs consumed

- The endpoints published by `disagg-profile-handler` for the encoder-cache transfer (optional).
- The `Compat` attribute (`compat-extractor`) of the candidates and of the published endpoints. The attribute is a required data dependency: the configuration must have a `compat-extractor` that writes it.
- Whether an endpoint in the pool carries a key, from the same `compat-extractor` instance.

#### Configuration

##### Parameters
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `compatAttributeKey` | `string` | No | `ec-compat` | `attributeKey` of the `Compat` attribute that holds the encoder-cache compatibility. |
| `compatProducerName` | `string` | No | `compat-extractor` | Name of the `compat-extractor` instance that writes the attribute. |

##### Example

E/P/D in `decode-first` order:

```yaml
plugins:
  - type: compat-extractor
    parameters:
      keys:
        - attributeKey: ec-compat
          keyLabel: llm-d.ai/ec-compat-key
          acceptLabelPrefix: accept.ec-compat.llm-d.ai/
  - type: ec-compat-filter
  - type: always-disagg-pd-decider
  - type: always-disagg-multimodal-decider
  - type: disagg-profile-handler
    parameters:
      deciders:
        prefill: always-disagg-pd-decider
        encode: always-disagg-multimodal-decider
schedulingProfiles:
  - name: encode
    plugins:
      - pluginRef: encode-filter
      - pluginRef: ec-compat-filter
      - pluginRef: max-score-picker
  - name: prefill
    plugins:
      - pluginRef: prefill-filter
      - pluginRef: ec-compat-filter
      - pluginRef: max-score-picker
```

#### Limitations

- The plugin is Alpha, so the EPP must run with `--allow-experimental-plugins`.
- The filter has an effect only with `disagg-profile-handler`. With [`header-profile-handler`](../headerprofile/README.md), each stage is a separate scheduling call, no endpoints are published, and the filter keeps every candidate. A deployment with a `DisaggregatedSet` gets the pairing rule from [`disaggregatedset-rollout-screener`](../../../requesthandling/screener/disaggregatedsetrollout/README.md).
- In `decode-first` order, the encode candidates are compared with the decode pick also when a prefill stage runs for the request. The filter can remove an encode endpoint whose encoder cache the prefill endpoints can read. When it removes every encode candidate, the request runs without an encode stage. In E/P/D, give the decode endpoints a key that the encode endpoints match.
- The filter has no fallback for a stage that must run. When it removes every candidate of that stage, the request fails. Without the filter, the same request is sent to an incompatible pair. The request fails in two cases:
  - `decode-first` E/P/D, when the decode pick can read the encode pick and no prefill candidate can. The encode pick is compared with the decode pick only, and the prefill stage must run after it. This occurs when the decode endpoints accept a key that the prefill endpoints do not accept. It also occurs during a rollout of the key label, when the encode and decode endpoints carry the key before the prefill endpoints. To prevent it, make sure that a prefill endpoint can read each encode key that the decode endpoints can read, and add the key label to the prefill endpoints first.
  - `prefill-first`, for a request without a prefill pick: each request in E/PD, and a request without a P/D route in E/P/D. The encode profile runs before the decode profile, so no reader is picked and the encode candidates are not compared. The request fails when no decode candidate can read the encode pick. To prevent it, make sure that a decode endpoint can read each encode key in the pool.
- During a rollout of the key label, a request can run without an encode stage.

---

## Related Documentation

- [Disaggregation Architecture](../../../../../../../docs/disaggregation.md)
