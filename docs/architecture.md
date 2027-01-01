# llm-d Router Architecture

## Table of Contents

- [Overview](#overview)
- [Core Goals](#core-goals)
- [Filters, Scorers, and the Data Layer](#filters-scorers-and-the-data-layer)
  - [Core Design Principles](#core-design-principles)
  - [Routing Flow](#routing-flow)
- [Configuration](#configuration)
  - [API versions](#api-versions)
  - [`Plugins` Configuration](#plugins-configuration)
  - [`SchedulingProfiles` Configuration](#schedulingprofiles-configuration)
  - [Available plugins](#available-plugins)
- [Metric Scraping and the Data Layer](#metric-scraping-and-the-data-layer)
- [Disaggregated Encode/Prefill/Decode (E/P/D)](#disaggregated-encodeprefilldecode-epd)
- [InferencePool, InferenceObjective & InferenceModelRewrite Design](#inferencepool-inferenceobjective--inferencemodelrewrite-design)
  - [Current Assumptions](#current-assumptions)
- [References](#references)

---
## Overview

**llm-d** is an extensible architecture designed to schedule inference requests efficiently across model-serving pods.
 A central component of this architecture is the **Inference Gateway**, which builds on the Kubernetes-native
 **Gateway API Inference Extension** (GIE) to enable scalable, flexible, and pluggable request scheduling.

The design enables:

- Support for **multiple base models** within a shared cluster (see [InferencePool, InferenceObjective & InferenceModelRewrite Design](#inferencepool-inferenceobjective--inferencemodelrewrite-design))
- Efficient routing based on **KV cache locality**, **session affinity**, **load**, and
**model metadata**
- Disaggregated **Prefill/Decode (P/D)** execution
  - We have introduced experimental **Encode/Prefill/Decode (E/P/D and all its permutations)** execution. For a detailed explanation, see [Disaggregated Inference Serving](./disaggregation.md)
- Pluggable **filters** and **scorers**, backed by a pluggable **data layer**, for extensible scheduling

---

## Core Goals

- Schedule inference requests to optimal pods based on:
  - Base model compatibility
  - KV cache reuse
  - Load balancing
- Support multi-model deployments on heterogeneous hardware
- Enable runtime extensibility with pluggable logic (filters, scorers, data layer)
- Community-aligned implementation using GIE and Envoy + External Processing (EPP)

---

## Filters, Scorers, and the Data Layer

### Core Design Principles

- **Pluggability**: No core changes are needed to add new scorers or filters
- **Isolation**: Each component operates independently

---

### Routing Flow

See the upstream [Request Scheduler](https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/scheduling.md) doc for the canonical scheduling model.

#### Request Control

A configured `Responder` may answer a `GET` request locally before this flow starts. A local
response skips flow-control, endpoint selection, screening, data production, admission
plugins, and scheduling.

Request control runs once per request before any scheduling profiles:

1. Request headers are processed and flow-control admission completes
2. Endpoint candidates are located
3. Request handling data producers prepare per-request data using the located candidates
4. Global `Screener` plugins perform preliminary filtering of located endpoints
   - Each screener receives an independent copy of the same endpoint set, and their returned subsets are intersected
   - Most endpoint-selection plugins should implement a scheduling `Filter`, not a `Screener`
   - Use a `Screener` only for mandatory constraints that must apply to every scheduling profile
5. The remaining data producers prepare per-request data using the filtered candidate set
6. Admission plugins may reject the request
7. The scheduler runs the configured scheduling profiles using the filtered candidate set

A data producer runs in exactly one of steps 3 and 5. `requestHandler.dataProducers` lists the
producers that run during request handling, in step 3:

```yaml
requestHandler:
  dataProducers:
  - pluginRef: token-producer
```

A producer not listed also runs in step 3 when a screener or a listed producer consumes its data,
Required or Optional, directly or through other producers. This includes producers created
automatically. Every other producer runs in step 5. Producers in step 3 see every located candidate,
so their per-endpoint work grows with the candidates the screeners remove.

For example, `disaggregatedset-rollout-screener` with `revisionGating.affinity.prefixCache` consumes
`PrefixCacheMatchInfo`, so `approx-prefix-cache-producer` and the `token-producer` it consumes run in
step 3 with no `dataProducers` entry; see its
[producer setup](../pkg/epp/framework/plugins/requesthandling/screener/disaggregatedsetrollout/README.md#producer-setup).

Before request control starts, the EPP drops client copies of router-owned body fields:

- On the text routes (`/v1/chat/completions`, string `/v1/completions`, `/v1/messages`,
  `/v1/responses`) it drops `prompt_token_ids`, `prompt_render_fingerprint`,
  `render_fingerprint`, `kv_transfer_params`, `ec_transfer_params`, `input_ids`,
  `bootstrap_host`, `bootstrap_port`, `bootstrap_room`, `data_parallel_rank`, `routed_dp_rank`, and
  `disagg_prefill_dp_rank`. A worker uses client token IDs
  in place of the chat template.
- On the token routes (token-array `/v1/completions`, `/inference/v1/generate`,
  `/generate`) it keeps the token IDs and drops `kv_transfer_params`,
  `ec_transfer_params`, `bootstrap_host`, `bootstrap_port`, `bootstrap_room`,
  `data_parallel_rank`, `routed_dp_rank`, and `disagg_prefill_dp_rank`.

`kv_transfer_params` and `ec_transfer_params` name the pod that a worker pulls KV blocks
or encoder outputs from, and `kv_cache_report_mode` controls worker KV-event reporting. A
vLLM worker reads these fields from `vllm_xargs`, `sampling_params.extra_args`, and
`sampling_params.vllm_xargs`. On each route, the EPP handles those copies as it handles
the top-level transfer fields.
`bootstrap_host`, `bootstrap_port`, and `bootstrap_room` name the prefill pod and room
that an SGLang decode worker pulls KV blocks from. The sidecar writes its own values on
P/D requests. On decoder-only HTTP requests it removes client copies, as it removes
`do_remote_prefill` and `do_remote_decode`, under every
`bodyFieldsSanitizationPolicy`, including `trustCaller`.

EPP plugins such as `p2p-source-producer` write `kv_transfer_params` after this step, so
the drop does not affect them. `requestHandler.bodyFieldsSanitizationPolicy` controls the
behavior (`strip` by default):

```yaml
requestHandler:
  # "strip" (default): remove caller-supplied router-owned body fields.
  # "reject": return HTTP 400 for a text request that carries one of the fields.
  # "trustCaller": keep the fields. Use this when only trusted callers, such as
  # the Coordinator, can send requests to the gateway or standalone proxy in
  # front of this EPP.
  bodyFieldsSanitizationPolicy: reject
```

SGLang OpenAI routes give the `x-data-parallel-rank` header precedence over
`routed_dp_rank` in the body. The Coordinator strips the header from incoming
HTTP requests unless its `server.body_fields_sanitization_policy` is `trustCaller`.
SGLang also reads `x-override-bootstrap-host`, `x-override-bootstrap-port`,
`x-override-bootstrap-room`, `x-override-routed-dp-rank`, and
`x-override-disagg-prefill-dp-rank` ahead of the matching body fields. The EPP
drops client copies of these headers at ingress and removes them from the
forwarded request under every sanitization policy, and the standalone chart's
fail-open route removes them too. The EPP sets `x-override-routed-dp-rank` itself
on a request to a [data-parallel rank endpoint](data-parallel-ranks.md#rank-endpoints)
that does not go through the P/D sidecar.

To trust an internal caller such as the Coordinator while still sanitizing
direct client traffic, configure `requestHandler.trustedCallerAuth` with a
shared HMAC-SHA256 secret (from `secretEnv` or `secretFile`). When a request
carrying router-owned fields includes a valid `x-llm-d-trusted-caller-auth`
signature covering `x-llm-d-epp-profile` and the SHA-256 digest of the raw body,
the EPP keeps those fields. The EPP always removes `x-llm-d-trusted-caller-auth`
before forwarding requests upstream. In multi-hop topologies such as Coordinator
to hub EPP to cluster EPP, only the first EPP hop can verify the signature. The
EPP reads the secret once at startup, splits it on newlines, trims whitespace on
each line, and requires each key to be at least 32 bytes. Use printable keys
such as `openssl rand -base64 32` rather than raw random bytes.

```yaml
requestHandler:
  bodyFieldsSanitizationPolicy: strip
  trustedCallerAuth:
    secretFile: /etc/llm-d/caller-auth/secret
    # maxClockSkew: 60s
```

The EPP cannot edit a Vertex AI gRPC request, so a Vertex AI text request that carries
one of the fields gets HTTP 400 under both `strip` and `reject` unless it carries a
valid `x-llm-d-trusted-caller-auth` signature.

On a native gRPC generate route, the EPP drops client transfer and rank fields under
`strip` and `reject` unless the request carries a valid `x-llm-d-trusted-caller-auth`
signature. Those fields are `kv.kv_transfer_params`, `kv.ec_transfer_params`,
`kv.kv_transfer_params_json`, `kv.ec_transfer_params_json`, and `kv_hints` on
`vllm.Inference`, and `bootstrap_host`, `bootstrap_port`, `bootstrap_room`,
`routed_dp_rank`, and `disagg_prefill_dp_rank` on `sglang.api.v1`.

A model server serves admin RPCs on its generation port: `vllm.Control` on vLLM, and
`Abort`, weight updates, and `SetInternalState` on `sglang.api.v1.SglangService`. The EPP
treats a request as gRPC when it carries a gRPC `content-type`, or `te: trailers` on a
`/package.Service/Method` path suffix. It answers a gRPC call with `PERMISSION_DENIED` unless a
parser claims the method or the method is a health check (`/grpc.health.v1.Health/Check`,
`/grpc.health.v1.Health/Watch`, `/sglang.api.v1.SglangService/HealthCheck`,
`/vllm.grpc.engine.VllmEngine/HealthCheck`). `requestHandler.grpcAllowedMethods` adds
methods by full name:

```yaml
requestHandler:
  grpcAllowedMethods:
  - /vllm.Control/GetModelInfo
```

The EPP checks only the requests that pass through it.
[Restrict access to model server ports](../config/charts/README.md#restrict-access-to-model-server-ports)
has a `NetworkPolicy` for a direct call to a model server pod.

#### Scheduling

Each scheduling profile runs the following stages. Multiple profiles may run for one request, such as separate prefill and decode profiles.

1. **Filtering**
   - Pods in an `InferencePool` go through a sequential chain of filters
   - Pods may be excluded based on criteria like model compatibility, resource usage, or custom logic

2. **Scoring**
   - Filtered pods are scored using a weighted set of scorers
   - Scorers currently run sequentially (future: parallel execution)
   - Scorers access a shared datastore populated by the data layer

3. **Pod Selection**
   - The highest-scored pod is selected
   - If multiple pods share the top score, `max-score-picker` (the default) rotates among them round-robin

---

## Configuration

The llm-d Endpoint Picker relies on a YAML-based configuration—provided either as a file or an in-line parameter—to determine which lifecycle hooks (plugins) are active.

See the upstream [Configuration](https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/configuration.md) doc for the canonical schema.

Specifically, this configuration establishes the following components:

- `Plugins`: The specific plugins to instantiate, along with their parameters. Because each instantiated plugin is assigned a unique name, you can configure the same plugin type multiple times if necessary.

- `SchedulingProfiles`: A collection of profiles that dictate the exact set of plugins invoked when scheduling a given request.

The configuration text has the following form:

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- ....
- ....
schedulingProfiles:
- ....
- ....
```

The first two lines of the configuration are constant and must appear as is.

### API versions

| `apiVersion` | Status |
|---|---|
| `llm-d.ai/v1` | Current. |
| `llm-d.ai/v1alpha1` | Rejected. |

The field placements that differ between `v1alpha1` and `v1` are all under `dataLayer`:

| `v1alpha1` | `v1` |
|---|---|
| `crossReplicaSyncerPluginRef` | `crossReplica.syncerPluginRef` |
| `crossReplicaSyncInterval` | `crossReplica.syncInterval` |
| `crossReplicaPublishTimeout` | `crossReplica.publishTimeout` |
| `discovery.pluginRef` | `discovery.endpoints.pluginRef` |

Moving a `v1alpha1` configuration to `v1` means changing the `apiVersion` line, and, where these fields are set, writing them in their `v1` placement:

```yaml
# v1alpha1
dataLayer:
  discovery:
    pluginRef: my-discovery
  crossReplicaSyncerPluginRef: my-syncer
  crossReplicaSyncInterval: 500ms
  crossReplicaPublishTimeout: 2s

# v1
dataLayer:
  discovery:
    endpoints:
      pluginRef: my-discovery
  crossReplica:
    syncerPluginRef: my-syncer
    syncInterval: 500ms
    publishTimeout: 2s
```

All other `v1alpha1` fields keep their names, defaults, and meaning in `v1`.

### `Plugins` Configuration

The `plugins` section in the configuration defines the set of plugins that will be instantiated and their parameters. Each entry in this section has the following form:

```yaml
- name: aName
  type: a-type
  parameters:
    param1: val1
    param2: val2
```

#### `Plugin` Fields:

The fields in a plugin entry are:

- **name** (optional): provides a name by which the plugin instance can be referenced. If this field is omitted, the plugin's type will be used as its name.
- **type**: specifies the type of the plugin to be instantiated.
- **parameters** (optional): defines the set of parameters used to configure the plugin in question. The actual set of parameters varies from plugin to plugin.

### `SchedulingProfiles` Configuration

The `schedulingProfiles` section defines the set of scheduling profiles that can be used in scheduling
requests to pods. The number of scheduling profiles one defines, depends on the use case. For simple
serving of requests, one is enough. For disaggregated prefill, two profiles are required. Each entry
in this section has the following form:

```yaml
- name: aName
  plugins:
  - pluginRef: plugin1
  - pluginRef: plugin2
    weight: 50
```

#### `SchedulingProfile` Fields

The fields in a schedulingProfile entry are:

- **name**: specifies the scheduling profile's name.
- **plugins**: references plugins that implement `Filter`, `Scorer`, or `Picker` to run when this scheduling profile is chosen for a request.
- **pluginRef**: reference to the name of the plugin instance to be used
- **weight**: weight to be used if the referenced plugin is a scorer.
- **injectSaturationFilter**: set to `false` to keep the saturation detector out of the profile's filters. The default is `true`. See [Default plugins](#default-plugins).

Exactly one profile handler chooses which scheduling profiles run for each request. The EPP fails
to start when the configuration lists more than one profile handler, or defines more than one
scheduling profile without one. `single-profile-handler` supports exactly one profile; for more
profiles, configure `disagg-profile-handler` or `header-profile-handler`.

A complete configuration might look like this:

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: token-producer
  parameters:
    modelName: model-name
- type: precise-prefix-cache-producer
  parameters:
    tokenProcessorConfig:
      blockSizeTokens: 5
- type: prefix-cache-scorer
  parameters:
    prefixMatchInfoProducerName: precise-prefix-cache-producer
- type: decode-filter
- type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: decode-filter
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 50
```

If the configuration is in a file, the EPP command line argument `--config-file` should be used
 to specify the full path of the file in question. If the configuration is passed as in-line
 text the EPP command line argument `--config-text` should be used.

To check a configuration before deploying it, add `--validate-config`. The EPP then runs the same
 configuration checks as a real start (plugin types and parameters, scheduling profiles, data
 dependencies, plugin stability and the data layer setup), logs the result and exits with code 0
 when the configuration is valid or 1 when it is not. It does not connect to Kubernetes or start
 any server, so it runs anywhere the EPP binary does, such as a laptop or a CI job. It checks the
 configuration only, not whether the services that plugins connect to are reachable.

Pass the same flags as the real start, since validation checks them as well. A configuration
 without a discovery plugin runs in Kubernetes mode, which needs `--pool-name` or
 `--endpoint-selector`.

```bash
epp --validate-config --config-file epp-config.yaml --pool-name my-pool
```

Without `--pool-name` or `--endpoint-selector` this exits with code 1 and
 `either pool-name or endpoint-selector must be set`, as a real start would. Validation loads
 and checks `--objectives-file` with `--endpoint-selector` or file discovery.
 `InferencePool` discovery rejects `--objectives-file`.

Hot reload is disabled by default. Set `--watch-config-file` with `--config-file` to apply
supported changes to existing `schedulingProfiles` without restarting the EPP. Profile names
and all fields outside `schedulingProfiles` are set at startup; changes to them are rejected
and the last valid configuration remains active. The one exception is the `parameters` of a
plugin that implements `Reconfigurable`: the plugin validates the new parameters, refuses any it
can only take at startup, and applies them only once the whole reload is accepted. For example,
the `disaggregatedset-rollout-screener` takes a new `revisionGating.trafficSplit` this way.
`--config-text` cannot be watched.
If EPP cannot start the file watcher, it logs the setup error and polls the file every 30 seconds.

Watched configuration files have a 1 MiB limit. Mount the ConfigMap as a directory and point
`--config-file` at the file inside it. A ConfigMap file mounted with `subPath` stays at its
initial version. For Helm upgrades, see [Hot reload scheduling profiles](../config/charts/README.md#hot-reload-scheduling-profiles).

Feature gates can also be set with the `--feature-gates` command line argument, which takes a 
 comma-separated list of kubelet-style `name=bool` entries; a bare name enables the gate. These
 entries are applied after the configuration's own `featureGates` list, so they override it.

### Default plugins

The EPP injects these plugins when they are absent, so a configuration does not need to list them. Some
example configs list them anyway for clarity; that has the same effect as omitting them. To override
a default, configure it explicitly.

Scheduling:
- When `schedulingProfiles` is omitted, a single `default` profile is created and populated with the
  listed plugins that are filters, scorers, or pickers, in `plugins` order.
- When there is exactly one profile (including the auto-created `default`) and no handler is configured, `single-profile-handler` is added.
- A profile that lacks a picker gets the first `max-score-picker` in `plugins`, or the first picker in
  `plugins` when none is a `max-score-picker`. When no picker is configured, `max-score-picker` is added.
- A scorer's `weight` defaults to `1.0` when omitted.

RequestHandler:
- When no parsers are configured, `openai-parser`, `anthropic-parser`, `vllmhttp-parser`, and
  `systemone-parser` are used, followed by `passthrough-parser`. The fallback parser forwards
  [client HTTP paths](api-routing.md#client-http-paths), gRPC health checks and methods in
  `requestHandler.grpcAllowedMethods` without interpreting the payload.

FlowControl:
- The flow control admission layer itself is off by default; enable it with
  `featureGates: ["flowControl"]` in the configuration, or with
  `--feature-gates=flowControl=true` on the command line.
- `fcfs-ordering-policy`, `global-strict-fairness-policy`, `static-usage-limit-policy`, and
  `strict-band-selection-policy` are configured when absent.
- `utilization-detector` is configured as the saturation detector when none is set.
- With the `flowControl` feature gate enabled and a `utilization-detector` gating dispatch, directly
  or as a child of a `max-saturation-detector`, `inflight-load-producer` is added when the detector
  reads the default producer and it is not configured. A detector whose `inFlightLoadProducerName`
  names a producer that is not configured fails the configuration load.
- When the saturation detector implements the scheduling filter interface, as `utilization-detector`
  does, it is also appended as a filter to every scheduling profile that does not list it, whether or
  not the `flowControl` feature gate is enabled. With default parameters, `utilization-detector`
  removes endpoints whose metrics are missing or older than 200ms, whose waiting queue, less the
  requests whose KV transfer is in progress, is 5 or more, or whose KV cache utilization is 0.95 or
  more. When that would remove every endpoint, it keeps them all.
- A profile with `injectSaturationFilter: false` does not get that filter. Use it when the profile
  filters overloaded endpoints itself, for example with a
  [`utilization-filter`](../pkg/epp/framework/plugins/scheduling/filter/utilization/README.md) in
  front of `prefix-cache-affinity-filter`. The profile then also loses the detector's check for old
  metrics, unless its `utilization-filter` sets `metricsStalenessThreshold`. Flow control keeps using
  the detector.

DataLayer:
- `metrics-data-source` and `core-metrics-extractor` are injected and wired together. Skipped when
  `dataLayer.injectDefaults` is `false`, or when the config's own `dataLayer.sources` already lists a
  `metrics-data-source` or `multicluster-metrics-data-source` entry.

DataProducer:
- When a plugin needs data from a producer but none is configured, the default producer for that data
  is created automatically. Defaults: `token-producer`, `approx-prefix-cache-producer`,
  `mm-embeddings-cache-producer`, `inflight-load-producer`, `predicted-latency-producer`, `session-id-producer`,
  `session-state-producer` (Alpha; requires `--allow-experimental-plugins`), and
  `latency-observer-producer-hub` (Alpha; requires `--allow-experimental-plugins`).
  Creation is transitive, since an auto-created producer can itself require a data key with a default,
  and is bounded by the number of distinct default producers. Startup fails if a required data key is
  still unproduced when creation stops.
- A `precise-prefix-cache-producer` that is the only configured producer of `PrefixCacheMatchInfo`
  [also serves its default name](../pkg/epp/framework/plugins/requesthandling/dataproducer/preciseprefixcache/README.md),
  so no `approx-prefix-cache-producer` is created.

### Available plugins

To learn more about the available plugins, check the plugins [README.md](../pkg/epp/framework/plugins/README.md) file.

---

## Metric Scraping and the Data Layer

The data layer follows a Source -> Extract -> Attribute lifecycle:

- Data sources collect per-endpoint data. Some poll pods periodically, for metrics (e.g., memory
  usage, active adapters) or served models and LoRA adapters (via `/v1/models`); others react to
  endpoint or Kubernetes object change notifications
- Extractors populate per-endpoint attributes in the shared datastore for scorers
- Screeners and scoring can rely on numerical metrics or metadata (model ID, adapter tags)

The `models-responder` uses the per-endpoint model attributes for both its pool-wide
OpenAI-compatible `GET /v1/models` response and its request-control screening. The public
response does not expose endpoint identity. Inference screening uses the endpoint attributes
before profile selection.

Polling sources share one Collector goroutine per endpoint. The base tick starts at
`--refresh-metrics-interval` (default 50ms) and is lowered to the smallest positive
polling source `interval` when that is smaller, with a 50ms floor. Each polling source plugin accepts an
`interval` parameter (e.g. `"1s"`) that is rounded to the nearest multiple of the base tick;
when omitted, the source runs on every base tick. The runtime converts each source's
interval to base-tick multiples and schedules dispatches accordingly.

See the upstream [Data Layer](https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/datalayer.md) doc for the canonical model.

---

## Disaggregated Encode/Prefill/Decode (E/P/D)

When enabled, the router:

- Selects one pod for **Prefill** (prompt processing)
- Selects another pod for **Decode** (token generation)

> [!NOTE] 
> Encode disaggregation is an experimental feature. When enabled, the router 
> identifies all pods capable of encoding, and the vLLM sidecar distributes multimedia 
> requests to randomly selected pods from that subset. More sophisticated selection 
> strategies are planned for future versions.

The **vLLM sidecar** handles orchestration between Encode, Prefill and Decode stages. It allows:

- Queuing
- Local memory management
- Experimental protocol compatibility

> [!NOTE]
> The detailed E/P/D design is available in this document:
> [Disaggregated Inference Serving in llm-d](./disaggregation.md)

---

## Chunked Decode (Experimental, Deprecated)

> [!WARNING]
> Chunked decode is deprecated and will be removed after the two-release deprecation period.
> Deployments that set `--decode-chunk-size` still get chunked decode and log a deprecation
> warning at startup.

Chunked decode is an experimental feature of the pd-sidecar that splits the decode stage into a
sequence of shorter decode calls, each capped at a configurable token budget.
It applies to HTTP decode requests on the decoder-only, P2P-source, and serial NIXLv2 P/D paths
when they are not taken by data-parallel forwarding; other P/D connectors
(shared-storage, mooncake, sglang, offloading, MoRI-IO parallel write) and EC-only decode invoke
the decoder proxy directly without chunking.
After each chunk the generated text is appended to the conversation context so the next
chunk continues seamlessly from where the previous one left off.

### Why to use it

- Improve average Time-To-First-Token among all requests
- Prevent head-of-line blocking by long requests in run-to-completion
- Get more predictable execution time

### How it works

1. The sidecar receives a `/v1/chat/completions` request at the decode stage.
2. Each chunk is dispatched as a separate request to the local decoder with `max_tokens` capped
   at `decode-chunk-size`.
3. From the second chunk onward, `continue_final_message=true` and `add_generation_prompt=false` are
   set so the model continues the existing assistant turn rather than starting a new one. The
   generated text from the previous chunk is also appended to the request context.
4. Generation stops when the model returns a terminal `finish_reason` (anything other than `length`),
   or when the original token budget is exhausted.
5. For **non-streaming** requests, all chunk outputs are concatenated and returned as a single
   response. The `usage` field reports the original `prompt_tokens` (from the first chunk) and the
   total `completion_tokens` across all chunks.
6. For **streaming** requests, each chunk's tokens are re-emitted as SSE delta events in real time,
   and a `[DONE]` sentinel closes the stream once all chunks are complete.

### Configuration

Chunked decode is enabled with the deprecated pd-sidecar flag:

| Flag | Default | Description |
|---|---|---|
| `--decode-chunk-size` | `0` (disabled) | Deprecated. Token budget per chunk. Set to a positive integer to enable chunked decode. For best performance use a multiple of the KV cache block size. |

> [!NOTE]
> The sidecar falls back to a single regular decode call without chunking in any of these cases:
>
> - the request's `max_tokens` / `max_completion_tokens` is less than or equal to `--decode-chunk-size`.
> - the request sets `echo: true`, because the decoder would echo the accumulated assistant text on
>   every chunk.
> - the request sets `n` greater than 1, because each chunk would continue the text of the first
>   choice for every choice.
> - the request declares a non-empty `tools` array and does not set `tool_choice: none`, because a
>   tool call cannot be reassembled across chunk boundaries.
> - the request sets `structured_outputs`, or a `response_format` whose `type` is not `text`, because
>   vLLM applies the constraint to each chunk's output separately.

---

## InferencePool, InferenceObjective & InferenceModelRewrite Design

An `InferenceObjective` sets request priority within a pool.
An `InferenceModelRewrite` tells the EPP how to rewrite a request's model name,
with weighted targets for A/B tests and canary rollouts.
Requests that carry the same `x-llm-d-revision-decision-id` get the same weighted
target, so every coordinator phase of one request uses the same model. Requests
without the header get a random target in proportion to the weights. Without the
coordinator, a client that sets the header chooses its target among the rule's
targets.

### Current Assumptions

- An `InferencePool` selects the model-serving pods for one base model. To serve
  several base models in one cluster, deploy one pool and an associated EPP
  deployment for each model.
- In Gateway mode, pools can share a Gateway. Configure distinct `HTTPRoute`
  matches on that Gateway and point each rule's backend reference to the
  intended pool. For example, the Gateway chart's `httpRoute.baseModel`
  matches the `X-Gateway-Base-Model-Name` HTTP header. This match does not
  inspect the JSON request body.
- Size each pool's EPP from its traffic, prefix-matching configuration, and
  number of model-serving pods. See [EPP sizing](./operations.md#1-endpoint-picker-epp-sizing)
  for resource and replica sizing, and [high availability](./operations.md#4-high-availability-ha)
  for multi-replica scaling and failover topologies.

> [!NOTE]
> The llm-d Router repository defines `InferenceObjective` in `apix/v1` and
> `InferenceModelRewrite` in `apix/v1alpha2`.
> The Gateway API Inference Extension (GIE) defines the `InferencePool` API.

---

## References

- [Gateway API Inference Extension](https://github.com/kubernetes-sigs/gateway-api-inference-extension)
- [Envoy External Processing](https://www.envoyproxy.io/docs/envoy/latest/configuration/http/http_filters/ext_proc_filter)
- [Operations, Sizing, and High Availability Guide](./operations.md)
- [Inference API Routing](./api-routing.md)

### Canonical llm-d architecture (upstream)

- [Router overview](https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/README.md)
- [Proxy](https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/proxy.md)
- [Endpoint Picker (EPP)](https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/epp.md)
- [Configuration](https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/configuration.md)
- [Request Scheduler](https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/scheduling.md)
- [Request Handler](https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/request-handling.md)
- [Flow Control](https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/flow-control.md)
- [Data Layer](https://github.com/llm-d/llm-d/blob/main/docs/architecture/router/datalayer.md)
