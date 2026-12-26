# Disaggregated Inference Serving in llm-d

## Overview

This document describes the architecture and request lifecycle for enabling **disaggregated inference execution** in the llm-d Router. llm-d supports multiple disaggregation topologies:

- **EPD** (no disaggregation) – a single node handles all three functions (encode, prefill, and decode). This is the default mode when no disaggregation is configured.
- **P/D** (Prefill/Decode) – separates the prefill and decode stages onto different workers. This is functionally equivalent to EP/D, since prefill workers also handle encoding (multimodal processing) as part of the prefill stage.
- **E/PD** (Encode/Prefill-Decode) – offloads multimodal encoding to dedicated workers while a single worker handles prefill and decode.
- **E/P/D** (Encode/Prefill/Decode) – the full three-stage pipeline where each stage runs on a specialized worker.

> [!NOTE]
> The Encode (E) stage is only relevant for requests with multimodal content (images, video, or audio). For text-only requests, the encode stage is skipped regardless of the configured topology.

> [!WARNING]
> Encode disaggregation (E/PD and E/P/D) is under active development in both vLLM and llm-d-router.
> The implementation described here is a proof of concept (PoC) and is subject to change.

All topologies are driven by the unified `disagg-profile-handler` plugin, which selects active stages based on configuration, the user request (e.g., presence of multimodal content), and the system status (e.g., KV-cache hit ratio on the selected decode pod). The architecture aims to improve flexibility, scalability, and performance by enabling separation of inference stages onto different workers.

---

## Goals

- Enable routing of encode, prefill, and decode to different workers
- Maintain low latency and high throughput
- Improve resource utilization by specializing pods for each stage
- Support multimodal workloads by offloading encoding to dedicated workers
- Align with GIE-compatible architectures for potential upstreaming

---

## Key Components

| Component            | Role                                                                                                          |
| -------------------- | ------------------------------------------------------------------------------------------------------------- |
| **Encode Worker**    | Handles multimodal encoding (images, video, audio) for E/PD and E/P/D                                         |
| **Prefill Worker**   | Handles prefill stage using vLLM engine; in EP/D configuration, also handles encoding for multimodal requests |
| **Decode Worker**    | Handles decode stage and contains the sidecar for coordination                                                |
| **Sidecar (Decode)** | Orchestrates communication with encode/prefill workers and manages lifecycle                                  |
| **Envoy Proxy**      | Accepts OpenAI-style requests and forwards them to EPP                                                        |
| **EPP**              | Endpoint Picker, makes scheduling decisions                                                                   |

---

## Request Lifecycle

### Routing headers

EPP passes its stage decisions to the sidecar in request headers:
`x-llm-d-prefiller-host-port` and `x-llm-d-encoder-hosts-ports` carry the serving
addresses the sidecar connects to; `x-llm-d-kv-cache-prefill-p2p-host-port` and
`x-llm-d-kv-cache-source-p2p-host-port` carry the `OffloadingConnector` P2P tier
addresses of the prefill pod and of a cached-prefix source pod, which vLLM dials.
EPP also sends the first two under their pre-convention names
(`x-prefiller-host-port`, `x-encoder-hosts-ports`), so a sidecar that predates the
rename still routes. The old names are deprecated and will be removed. The source
header's retired names, `x-llm-d-kv-cache-source-host-port` and
`x-kv-cache-source-host-port`, carried the source pod's serving address; no component
sets or reads them. The source also travels
in the request body as `kv_transfer_params.remote_kv_source`, the form vLLM reads;
its header is the signal that the body carries it, so the sidecar reads the body
only then.

When the Prefill Worker serves several data-parallel ranks behind its port (see [Data-parallel ranks behind one port](data-parallel-ranks.md)), EPP also sends
`x-llm-d-prefiller-data-parallel-rank` with the data-parallel rank it picked on
the Prefill Worker. The sidecar sends that rank to the Prefill Worker as
`x-data-parallel-rank`. When only the Decode Worker is a rank endpoint, EPP
sends `x-llm-d-prefiller-data-parallel-rank: none`, and the sidecar removes
`x-data-parallel-rank` from the prefill request so the decode rank does not
reach the Prefill Worker. When neither worker is a rank endpoint, EPP omits the
header and the sidecar leaves any client or gateway `x-data-parallel-rank`
header unchanged on both legs. With `--moriio-dp-size` above 1, the sidecar
picks both ranks itself and ignores the header. With the Mooncake connector,
when the header is absent or `none`, the sidecar picks a prefill rank from the
prefill pod's bootstrap map so `x-data-parallel-rank` matches the
`remote_engine_id` sent to decode. With `--kv-connector=sglang`,
the sidecar sets `disagg_prefill_dp_rank` on both legs and `routed_dp_rank` on
prefill from `x-llm-d-prefiller-data-parallel-rank`, and sets `routed_dp_rank` on
decode from `x-data-parallel-rank` in the JSON body or gRPC `GenerateRequest`.
When `x-llm-d-prefiller-data-parallel-rank` is absent or `none`, the sidecar
omits `disagg_prefill_dp_rank` and prefill `routed_dp_rank`. Without
`disagg_prefill_dp_rank` (and without
`SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK=1`), SGLang's prefill
defaults to rank `bootstrap_room % dp_size`, and its decode reads
`disagg_prefill_dp_rank` to find the prefill rank.
The sidecar removes `x-override-routed-dp-rank` from a request with a prefill
or encode stage, because SGLang applies it ahead of the body and every stage
request is copied from the client request.

The sidecar sends no `x-data-parallel-rank` to Encode Workers. The header on
the client request is the rank of the Decode Worker.

The sidecar strips every spelling before forwarding, and EPP drops any value a
client supplies, so these headers are internal to the EPP-to-sidecar hop and are
never read from or passed to a model server.

The sidecar's disaggregated handler marks every response it writes with the
`x-llm-d-failed-stage` response header: the name of the stage that failed
(`prefill`, `encode`, or `decode`). When no stage failed it carries
`none-prefilled` if the prefill stage completed before the response was
written, and `none` otherwise. The EPP reads the header to charge a failure to
the endpoint that ran the stage: without it, a prefill failure reaches the EPP
as the decode endpoint's response status. `none-prefilled` tells the EPP the
prefill endpoint succeeded, which a successful response alone does not, since
decode can answer before prefill runs or completes. Only failures known before
the response is written name their stage:
prefill and encode failures, the concurrent-dispatch decode abort, which
writes the response itself, and a decode that sends no response headers within
`--decode-header-timeout`. The sidecar drops any value the model server set,
so only the sidecar marks stages, and the EPP strips the header before the
response reaches the client.

When both spellings are present the sidecar reads the old one, against the usual
preference for the current name. Sanitization was deployed under the old name,
so an EPP that predates the rename strips a client-supplied old name but
forwards the `x-llm-d-` one untouched; preferring the old name keeps a
client-supplied `x-llm-d-` value from overriding the target that EPP chose. An
upgraded EPP writes both with the same value, so the order changes nothing once
EPP is upgraded, and the `x-llm-d-` name is read on its own once the old names
are removed.

#### Upgrade order

**Upgrade EPP before rolling the decode and sidecar pods.** Until EPP is
upgraded it does not strip client-supplied `x-llm-d-` routing headers on
ingress. On a request that EPP leaves undisaggregated there is no old-name value
to prefer, so a client-supplied `x-llm-d-` header would reach an upgraded
sidecar as the only stage target. Upgrading EPP first means every inbound
spelling is rejected at ingress before any sidecar reads it. This matters most
with `--enable-ssrf-protection=false` (the default), where the sidecar does not
check a target against the InferencePool; see
[SSRF Protection](#ssrf-protection).

### P/D (Prefill/Decode)

1. **User Request** – Sent via OpenAI API to the Envoy Proxy
2. **EPP Scheduling Decision** – The `disagg-profile-handler` runs stages in order:
   1. **Decode**: always runs first, selects a decode pod
   2. **Prefill** (optional): the PD decider evaluates prompt length and prefix-cache hit; if disaggregation is warranted, a prefill pod is selected
3. **Execution** – Request lands on Decode Worker:
   - If `x-llm-d-prefiller-host-port` header doesn't exist → runs both stages locally
   - If `x-llm-d-prefiller-host-port` header exists → sidecar sends prefill to the selected Prefill Worker, then runs decode locally
4. **Response Flow** – decode sidecar → Envoy → EPP → User

### E/PD (Encode/Prefill-Decode)

For multimodal requests (images, video, audio), the encode stage can be disaggregated to dedicated workers:

1. **User Request** – Multimodal request sent via OpenAI API
2. **EPP Scheduling Decision** – The `disagg-profile-handler` runs stages in order:
   1. **Decode**: selects a decode pod
   2. **Encode** (optional): the encode decider checks for multimodal content; if present, an encode pod is selected
3. **Execution** – Request lands on Decode Worker:
   - If encode was scheduled → sidecar sends encoding work to the selected Encode Worker(s) via the `x-llm-d-encoder-hosts-ports` header
   - Encode Worker processes multimodal content and returns encoding metadata (embedding references)
   - Decode Worker reads embeddings via EC_Connector and runs prefill + decode locally
4. **Response Flow** – decode sidecar → Envoy → EPP → User

### E/P/D (Encode/Prefill/Decode)

The full three-stage pipeline combines both encode and prefill disaggregation:

1. **User Request** – Multimodal request sent via OpenAI API
2. **EPP Scheduling Decision** – The `disagg-profile-handler` runs all three stages in order:
   1. **Decode**: selects a decode pod
   2. **Encode** (optional): if multimodal content is detected, an encode pod is selected
   3. **Prefill** (optional): if the PD decider determines disaggregation is beneficial, a prefill pod is selected
3. **Execution** – Request lands on Decode Worker:
   - If encode was scheduled → sidecar sends encoding work to the selected Encode Worker(s) via the `x-llm-d-encoder-hosts-ports` header
   - Encode Worker processes multimodal content and returns encoding metadata (embedding references)
   - If prefill was scheduled → sidecar sends prefill to Prefill Worker via the `x-llm-d-prefiller-host-port` header
   - Prefill Worker reads embeddings via EC_Connector and executes prefill operation
   - Decode Worker runs decode locally
4. **Response Flow** – decode sidecar → Envoy → EPP → User

---

## Architectural Details

### P/D Sequence

```mermaid
sequenceDiagram
  participant C as Client
  participant I as Inference Gateway
  participant DS as Decode Worker Sidecar
  participant D as Decode Worker(vLLM)
  participant P as Prefill Worker(vLLM)

  C->>I: Inference Request
  I->>DS: Request is sent to the Decode Worker Sidecar <br/> with the selected Prefill worker set in a header.
  DS->>P: Remote Prefill with prompt(max_tokens=1)
  P-->>P: Run prefill
  P->>DS: Remote kv parameters
  DS->> D: Request is sent to the Decode Worker (vLLM) with remote_prefill true, <br/>prefill ID and memory block IDs
        D-->>P: Read kv-cache
        D-->>D: Schedule decode into queue & run decode
  D->>DS: Inference Response
  DS->>I: Inference Response
  I->>C: Inference Response
```

### E/PD Sequence

```mermaid
sequenceDiagram
  participant C as Client
  participant I as Inference Gateway
  participant DS as Decode Worker Sidecar
  participant E as Encode Worker
  participant D as Decode Worker(vLLM)

  C->>I: Multimodal Inference Request
  I->>DS: Request with x-llm-d-encoder-hosts-ports header
  DS->>E: Send multimodal content for encoding
  E-->>E: Process images/video/audio
  E->>DS: Encoding metadata (embedding references)
  DS->>D: Request with encoding metadata
  D-->>E: Read embeddings via EC_Connector
  D-->>D: Run prefill + decode locally
  D->>DS: Inference Response
  DS->>I: Inference Response
  I->>C: Inference Response
```

### E/P/D Sequence

```mermaid
sequenceDiagram
  participant C as Client
  participant I as Inference Gateway
  participant DS as Decode Worker Sidecar
  participant E as Encode Worker
  participant P as Prefill Worker(vLLM)
  participant D as Decode Worker(vLLM)

  C->>I: Multimodal Inference Request
  I->>DS: Request with x-llm-d-encoder-hosts-ports <br/> and x-llm-d-prefiller-host-port headers
  DS->>E: Send multimodal content for encoding
  E-->>E: Process images/video/audio
  E->>DS: Encoding metadata (embedding references)
  DS->>P: Remote Prefill with prompt and encoding metadata (max_tokens=1)
  P-->>E: Read embeddings via EC_Connector
  P-->>P: Run prefill
  P->>DS: Remote kv parameters
  DS->>D: Request with remote_prefill true, <br/>prefill ID and memory block IDs
        D-->>P: Read kv-cache
        D-->>D: Schedule decode into queue & run decode
  D->>DS: Inference Response
  DS->>I: Inference Response
  I->>C: Inference Response
```

### Sidecar Responsibilities (Decode Only)

- Receives EPP metadata (decode pod, optional encode pod(s), optional prefill pod)
- If encode endpoints are present, sends multimodal content to Encode Worker(s), waits for results and validates them
- If prefill endpoint is present, sends prefill request to Prefill Worker, waits for results and validates them
- Launches local decode job
- Sends final response

> [!NOTE]
> No sidecar or coordination logic is needed on the prefill or encode nodes.

---

### Draining before the Decode engine stops

vLLM's `--shutdown-timeout` covers only requests the engine has received. A request
still waiting for prefill in the sidecar is not one of them, so the engine can exit
first. To prevent that, start the sidecar with `--metrics-port` and have the model
server's `preStop` hook call `POST /drain` on that port. The call is accepted only
over loopback. It returns once the sidecar has no active inference request, and new
inference requests get a 503 while it is open.

```yaml
terminationGracePeriodSeconds: 200 # >= sleep + --max-time + --shutdown-timeout + buffer
containers:
  - name: vllm
    args: ["--shutdown-timeout=45"] # add to your existing args
    lifecycle:
      preStop:
        exec:
          command:
            - /bin/sh
            - -c
            # sleep lets the pod leave the InferencePool before requests are rejected
            - sleep 15; curl -fsS --max-time 110 -X POST http://127.0.0.1:9090/drain
```

With `--metrics-cert-dir` set, use `curl -k https://...`. The hook needs `curl` in
the model server image.

The `sleep` narrows the window before the engine stops, and
`terminationGracePeriodSeconds` leaves time for the drain to finish. Neither removes
the window: admission reopens when `/drain` returns, so a request arriving before
vLLM stops can still fail.

If a proxy in the pod forwards to the metrics port over loopback, `/drain` accepts
a remote caller.

`preStop` also runs when failed liveness or startup probes trigger a restart. If the
engine hangs with requests open, this hook delays that restart by about 125 seconds
(`15 + 110`). Set a shorter probe-level `terminationGracePeriodSeconds` to limit the
delay.

Run the sidecar as a native sidecar (an init container with `restartPolicy: Always`).
A regular container gets SIGTERM during the `sleep` and closes the metrics port
before `/drain` is called.

## Worker Selection Logic

- **Decode Worker**: Prefer longest prefix match / kv-cache utilization (depends on available scorers) and low load
- **Prefill Worker**: Same scoring criteria as decode
- **Encode Worker**: Selected when multimodal content is detected in the request

> **Skip prefill** when:
>
> - Prefix match / kv-cache hit is high
> - Prompt is very short

> **Skip encode** when:
>
> - Request contains no multimodal content (text-only)
> - Encode decider rejects the request

---

## Drawbacks & Limitations

- Slight increase in TTFT for disaggregated P/D and E/P/D
- Additional network hops for E/P/D (encode → prefill → decode)
- Possibility of stranded memory on prefill crash
- The need for timeout and retry logic

---

## Design Benefits

- **Flexibility**: Enables per-request specialization and resource balancing
- **Scalability**: Clean separation of concerns for easier ops and tuning
- **Upstream-ready**: Follows GIE-compatible request handling
- **Minimal Changes**: Only decode node includes orchestration sidecar

---

## Future Considerations

- Cache coordination (we can talk about 3 different types of cache: KV-cache, embeddings, and multimedia content)
- Pre-allocation of kv blocks in the decode node, push cache from the prefill to the decode worker during calculation
- More sophisticated encode worker selection (e.g., load-aware scheduling, cache content, locality-aware placement)

---

## Integrating External Prefill/Decode Workloads

The llm-d Router supports integration with external disaggregated encode/prefill/decode (E/P/D) workloads or other inference frameworks that follow the same E/P/D separation pattern but use **different Kubernetes Pod labeling conventions**.

### Labeling Convention Flexibility

By default, llm-d uses the label key `llm-d.ai/role` with values:

- `"encode"` → encode-only pods (multimodal encoding)
- `"prefill"` → prefill-only pods
- `"decode"` → decode-capable pods
- `"encode-prefill"` → pods capable of both encode and prefill (EP/D or P/D)
- `"encode-decode"` → pods capable of both encode and decode (E/PD, rare)
- `"prefill-decode"` → pods capable of both prefill and decode
- `"encode-prefill-decode"` → pods capable of all three stages

However, external systems may use alternative labels like:

```yaml
role: encode
role: prefill
role: decode
```

To accommodate this **without code changes**, you can configure the **EndpointPickerConfig** to use the generic `label-selector-filter` plugin instead of the hardcoded `encode-filter` / `prefill-filter` / `decode-filter`.

### Configuration Examples

#### P/D Configuration

Below is a minimal `EndpointPickerConfig` for P/D disaggregation using custom labels:

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  # Prefill selection: match Pods with label role=prefill
  - type: label-selector-filter
    name: "prefill-pods"
    parameters:
      matchExpressions:
        - key: "role"
          operator: In
          values: ["prefill"]
  # Decode selection: match Pods with label role=decode
  - type: label-selector-filter
    name: "decode-pods"
    parameters:
      matchExpressions:
        - key: "role"
          operator: In
          values: ["decode"]
  - type: approx-prefix-cache-producer
    parameters:
      autoTune: false
      blockSizeTokens: 5
      maxPrefixTokensToMatch: 1280
      lruCapacityPerServer: 31250
  - type: prefix-cache-scorer
  - type: max-score-picker
  - type: prefix-based-pd-decider
    parameters:
      nonCachedTokens: 8
      promptTokens: 0
  - type: disagg-profile-handler
    parameters:
      profiles:
        prefill: prefill
        decode: decode
      deciders:
        prefill: prefix-based-pd-decider
schedulingProfiles:
  - name: prefill
    plugins:
      - pluginRef: "prefill-pods"
      - pluginRef: "max-score-picker"
      - pluginRef: "prefix-cache-scorer"
  - name: decode
    plugins:
      - pluginRef: "decode-pods"
      - pluginRef: "max-score-picker"
      - pluginRef: "prefix-cache-scorer"
```

#### E/P/D Configuration

Below is an `EndpointPickerConfig` for full E/P/D disaggregation using custom labels:

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  # Encoding selection: match Pods with label role=encode
  - type: label-selector-filter
    name: "encode-pods"
    parameters:
      matchExpressions:
        - key: "role"
          operator: In
          values: ["encode"]
  # Prefill selection: match Pods with label role=prefill
  - type: label-selector-filter
    name: "prefill-pods"
    parameters:
      matchExpressions:
        - key: "role"
          operator: In
          values: ["prefill"]
  # Decode selection: match Pods with label role=decode
  - type: label-selector-filter
    name: "decode-pods"
    parameters:
      matchExpressions:
        - key: "role"
          operator: In
          values: ["decode"]
  - type: approx-prefix-cache-producer
    parameters:
      autoTune: false
      blockSizeTokens: 5
      maxPrefixTokensToMatch: 1280
      lruCapacityPerServer: 31250
  - type: prefix-cache-scorer
  - type: max-score-picker
  - type: always-disagg-multimodal-decider
  - type: prefix-based-pd-decider
    parameters:
      nonCachedTokens: 8
      promptTokens: 0
  - type: disagg-profile-handler
    parameters:
      profiles:
        encode: encode
        prefill: prefill
        decode: decode
      deciders:
        encode: always-disagg-multimodal-decider
        prefill: prefix-based-pd-decider
schedulingProfiles:
  - name: encode
    plugins:
      - pluginRef: "encode-pods"
  - name: prefill
    plugins:
      - pluginRef: "prefill-pods"
      - pluginRef: "max-score-picker"
      - pluginRef: "prefix-cache-scorer"
  - name: decode
    plugins:
      - pluginRef: "decode-pods"
      - pluginRef: "max-score-picker"
      - pluginRef: "prefix-cache-scorer"
```

---

## Diagram

![Disaggregated Encode/Prefill/Decode Architecture](./images/epd_architecture.png)

TODO: add E/P/D diagram

---

## Deciders

Deciders are handler plugins responsible for determining whether a disaggregated stage should be executed for a given request.

### PD Deciders

PD deciders determine whether prefill should be offloaded to a separate worker, based on the properties of the request prompt.

#### Prefix-Based PD Decider

The `prefix-based-pd-decider` plugin compares the request's non-cached suffix on the selected decode endpoint against a threshold. Which role the plugin fills depends on the deployment topology:

- **Sidecar-based P/D deployments** wire the plugin as a `disagg-profile-handler` decider — it routes prefill remotely when the threshold is met (see [Profile Handler Configuration](#profile-handler-configuration)). Sidecar deployments do not emit `Prefer: if-available`, so the conditional-decode gate is dormant here.
- **Coordinator-based deployments** use the default profile handler and declare the plugin at the top level. Only its `PreRequest` hook runs, enforcing the conditional-decode gate: `Prefer: if-available` requests are answered with HTTP 204 and not forwarded when the same threshold would trigger remote prefill.

Both roles read the same `nonCachedTokens` / `promptTokens` parameters. Declaring **two named instances** of this plugin in the same config (e.g., one wired as a decider, another as a standalone gate) with different parameters is not supported: the plugin memoizes its per-request decision keyed by plugin type, so the first instance to evaluate a given request populates the cache and the second reads that cached decision — its own parameters silently do not apply.

**SGLang is not supported.** An SGLang decode server cannot prefill locally: it rejects a request that carries no bootstrap room id with HTTP 400. Every request this plugin keeps local, and every `Prefer: if-available` request its gate forwards, reaches the decode server alone and fails. With the default `nonCachedTokens: 0` the decider never selects prefill, so every request fails. Use `always-disagg-pd-decider` with SGLang. The cost is that SGLang deployments run remote prefill and a KV transfer for every request, including short prompts and prompts already cached on the decode worker, which adds latency that a local prefill would avoid.

**How It Works**

- Once a decode pod is selected, the decider checks how many tokens from the incoming prompt have already been sent to this pod

- If the prompt length is shorter than the configured prompt length threshold (promptTokens), the full request runs locally on the decode worker without remote prefill

- If the remaining non-cached suffix length is at least the configured threshold (nonCachedTokens), disaggregation is triggered: the prefill will run remotely on a prefill pod, and decode locally on the decode pod

- If the non-cached suffix is shorter than the threshold, the full request runs locally on the decode worker without remote prefill

**Configuration**

```yaml
- type: prefix-based-pd-decider
  parameters:
    nonCachedTokens: 8
    promptTokens: 0
```

**Parameter:**

- `nonCachedTokens`: Non-cached suffix length in tokens at which the plugin's gate fires: it triggers disaggregation for normal requests, or answers HTTP 204 No Content for `Prefer: if-available` requests. `0` disables both.
- `promptTokens`: Minimum prompt length in tokens before the plugin's routing and gating logic applies. Prompts shorter than this run locally on the decode worker without remote prefill; the conditional-decode gate honors the same shortcut. `0` disables it.
- `prefixMatchInfoProducerName`: Name of the prefix-cache producer whose cache state the decider reads for both the disaggregation decision and the conditional-decode gate. If unspecified, the `approx-prefix-cache-producer` is used.

**Conditional-decode gate**

Requests carrying `Prefer: if-available` (used by the coordinator's speculative early-decode step, see [coordinator_architecture.md](coordinator_architecture.md)) are gated by the plugin using the same `promptTokens` / `nonCachedTokens` thresholds as the disaggregation decision: when the chosen decode endpoint's non-cached suffix would trigger remote prefill, the plugin answers HTTP 204 No Content so the coordinator continues the pipeline at encode/prefill/decode. The router does not count this answer as an error (see [metrics.md](metrics.md#request-outcomes)). Cache state is read as unweighted contiguous blocks, so a RAM-cached prefix contributes its full token count.

Deployments that do not declare any conditional-decode gate plugin still reject `Prefer: if-available` requests: the director rejects unclaimed conditional-decode requests with 412 Precondition Failed by default so a missing gate plugin surfaces as the coordinator's cache-miss fallback rather than a silent forward. The router counts this 412 as an error.

Envoy answers a gRPC request with HTTP 200 and a gRPC status. A `Prefer: if-available` gRPC request that the router answers with 204 or 412 gets the status `FAILED_PRECONDITION` in place of the HTTP status.

A minimal coordinator-topology configuration:

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - type: token-producer
  - type: approx-prefix-cache-producer
  - type: prefix-cache-scorer
  - type: max-score-picker
  - type: prefix-based-pd-decider
    parameters:
      nonCachedTokens: 8
schedulingProfiles:
  - name: decode
    plugins:
      - pluginRef: "prefix-cache-scorer"
      - pluginRef: "max-score-picker"
```

The plugin declares `PrefixCacheMatchInfo` and `TokenizedPrompt` as required dependencies, so a missing producer surfaces as a startup error rather than a silent per-request forward.

Full P/D and E/P/D configurations that combine the decider and gate roles are in [Configuration Examples](#configuration-examples).

#### Always-Disagg PD Decider

The `always-disagg-pd-decider` is a simpler alternative used mainly for testing or benchmarking.
It always triggers disaggregation, regardless of prefix cache state or prompt characteristics.

**Configuration example:**

```yaml
- type: always-disagg-pd-decider
```

> [!NOTE]
> This plugin accepts no parameters.

It’s useful for validating end-to-end prefill/decode splitting and comparing system performance under forced disaggregation.

#### NIXL-Health PD Decider

The `nixl-health-pd-decider` wraps another PD decider. It declines remote prefill for a decode endpoint whose engine reports failed NIXL KV cache transfers (`vllm:nixl_num_failed_transfers_total`) at or above a threshold within a window. For a decline period that grows while the failures continue, the decode endpoint serves requests without remote prefill. Parameters and limitations are in the [plugin README](../pkg/epp/framework/plugins/scheduling/profilehandler/disagg/README.md#nixlhealthpddecider).

### Encode Deciders

Encode deciders determine whether multimodal encoding should be offloaded to dedicated encode workers.

#### Always Disagg Multimodal Decider

The `always-disagg-multimodal-decider` triggers encode disaggregation whenever the request contains multimodal content (images, video, or audio). Text-only requests are never sent to encode workers.

**Configuration example:**

```yaml
- type: always-disagg-multimodal-decider
```

> [!NOTE]
> This plugin accepts no parameters.

It checks for the presence of `image_url`, `audio_url`, `video_url`, or `input_audio` content blocks in the chat-completions request body. If any multimodal content is found, the encode stage is activated.

---

## Profile Handler Configuration

The `disagg-profile-handler` plugin is the entry point for all disaggregation topologies. Active stages are determined by which deciders are configured.

### Parameters

- `stageOrder` (optional, default: `decode-first`): order of execution for disaggregation stages.
  - `decode-first`: Decode runs first, followed by Encode (optional) and Prefill (optional). The PD decider inspects the chosen decode pod's cache state to determine whether prefill should be disaggregated.
  - `prefill-first`: Prefill runs first, followed by Encode (optional) and Decode. When the prefill profile is configured, prefill always runs, and the chosen prefill pod is published so the decode stage can apply topology affinity constraints (e.g., co-locating decode on the same rack).
- `profiles` (optional): names of the scheduling profiles to use.
  - `decode` (default: `decode`)
  - `prefill` (default: `prefill`)
  - `encode` (default: `encode`)
- `deciders` (optional): decider plugins that control whether each stage runs.
  - `prefill`: enables P/D disaggregation when set (used in `decode-first` mode).
  - `encode`: enables E disaggregation when set.

### Examples

#### Decode-only (no disaggregation)

No deciders are configured -- all requests are handled by the decode profile alone.

```yaml
- type: disagg-profile-handler
```

#### P/D (Prefill/Decode, Decode-First)

```yaml
- type: disagg-profile-handler
  parameters:
    deciders:
      prefill: prefix-based-pd-decider
```

Custom profile names (if your scheduling profiles are not named `decode`/`prefill`):

```yaml
- type: disagg-profile-handler
  parameters:
    profiles:
      decode: my-decode
      prefill: my-prefill
    deciders:
      prefill: prefix-based-pd-decider
```

#### P/D (Prefill/Decode, Prefill-First)

In `prefill-first` mode, prefill runs first without requiring a PD decider, and publishes the selected prefill endpoint so subsequent decode scheduling can match against it (e.g., via topology affinity).

```yaml
- type: disagg-profile-handler
  parameters:
    stageOrder: prefill-first
```

#### E/PD (Encode/Prefill-Decode)

```yaml
- type: disagg-profile-handler
  parameters:
    deciders:
      encode: always-disagg-multimodal-decider
```

#### E/P/D (Encode/Prefill/Decode)

```yaml
- type: disagg-profile-handler
  parameters:
    deciders:
      prefill: prefix-based-pd-decider
      encode: always-disagg-multimodal-decider
```

---

## Sidecar Configuration

The decode sidecar proxy is responsible for coordinating KV cache transfers between vLLM instances during disaggregated inference. It must be configured with the correct connector protocol matching the vLLM `kv_connector` used on the serving pods.

### KV Connector (`--kv-connector`)

Specifies which KV transfer protocol the sidecar uses to coordinate prefill/decode disaggregation. This flag corresponds to the vLLM-side `kv_connector` value set in `--kv-transfer-config` on the serving pods, but uses its own naming convention.

| `--kv-connector` value | vLLM `kv_connector`                                                                | Description                                                                                                          |
| ---------------------- | ---------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `nixlv2` (default)     | `NixlConnector`                                                                    | NIXL-based KV transfer using RDMA/GPU-direct                                                                         |
| `shared-storage`       | `ExampleConnector` (named `SharedStorageConnector` before vllm-project/vllm#30201) | KV transfer via shared filesystem                                                                                    |
| `sglang`               | —                                                                                  | SGLang disaggregation protocol                                                                                       |
| `mooncake`             | `MooncakeConnector`                                                                | [Mooncake](https://github.com/kvcache-ai/Mooncake) KV transfer using RDMA                                            |
| `offloading`           | `OffloadingConnector`                                                              | KV transfer over the vLLM CPU offloading tier. The decoder pulls KV from the prefiller via the `p2p` secondary tier. |

With `nixlv2` and `mooncake`, `kv_transfer_params` name the KV of one prompt, so the
sidecar sends a `/v1/completions` request with several prompts to the decoder only.

With `offloading`, the sidecar dispatches prefill and decode concurrently. It
injects role-keyed `kv_transfer_params`, each key named for the remote party it
describes: the prefiller receives `{"remote_decoder": {"kv_request_id": <id>}}`
(no peer address), and the decoder receives `{"remote_prefiller":
{"kv_request_id": <id>, "remote_host": <prefiller host>, "remote_port":
<prefiller P2P port>}}` so it can pull KV from the prefiller. The host and port
come from the `x-llm-d-kv-cache-prefill-p2p-host-port` header, which the EPP
`p2p-source-producer` sets to the prefiller's address and the P2P tier port it
computes from the prefiller's data parallel rank. The sidecar connects to the
prefiller at `x-llm-d-prefiller-host-port` as for every connector. A prefill
request without the P2P address header, or with a value that is not a `host:port`
with a TCP port, fails with 500 before any pod request is sent: the EPP must run
`p2p-source-producer`. The plugin has Alpha stability, so the EPP must also start
with `--allow-experimental-plugins`.

When the request carries the `x-llm-d-kv-cache-source-p2p-host-port` header and its body
`kv_transfer_params.remote_kv_source` (both written by the EPP `p2p-source-producer`
in one step, naming a peer holding more cached prefix than the pod computing the
prefix, with its P2P tier port), the sidecar reads the body, validates the block and
carries it into the request it builds so vLLM pulls the cached prefix over the P2P
tier instead of recomputing it. Without the header the sidecar does not look for a
source in the body. Under disaggregation the prefill request carries
`{"remote_decoder": {...}, "remote_kv_source": {"kv_request_id": <own id>,
"remote_host": <source host>, "remote_port": <source P2P port>}}` (the only
supported multi-key combination); without a prefiller the decoder-only request
carries `{"remote_kv_source": {...}}` alone. A malformed or disallowed source is
removed from the body and the request proceeds without a pull, as is a source whose
host and port are the prefill pod's own P2P tier address. A connector that
cannot pull over the P2P tier does not read the field: only `offloading`, or
NIXLv2 with `--enable-p2p-pull`, honors it. For the pulled blocks to be servable, the source
pod must offload its generated (decode-phase) KV: set `offload_prompt_only:
false` in its `kv_connector_extra_config` (the default `true` offloads only
prefill blocks).

With encode/prefill/decode disaggregation, the sidecar carries the validated
source through the encode stage into the prefill request it builds. With
encode/decode disaggregation, the decoder-only request it builds after the
encode stage carries the source the same way. The same connector and flag
requirements apply.

Both prefill and decode pods require the following `--kv-transfer-config`:

```json
{
  "kv_connector": "OffloadingConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "spec_name": "TieringOffloadingSpec",
    "cpu_bytes_to_use": <bytes>,
    "secondary_tiers": [{"type": "p2p", "host": "<POD_IP>", "port": <p2pConnectorPort>}]
  }
}
```

`host` must be the pod's own IP at runtime (use the Kubernetes downward API env var `status.podIP`). `port` must match the `p2p-source-producer`'s `p2pConnectorPort` (default `7777`) when each pod is a complete DP group; wide-EP worker pods instead set the compensated `P2P_BASE` (see the wide-EP paragraph below). `cpu_bytes_to_use` controls the CPU KV offload buffer size; size it to hold the KV for the expected concurrent in-flight transfers. `OffloadingConnector` is available in vLLM nightly builds from 2026-06-30 onward (commit `bec232a`, [PR #42285](https://github.com/vllm-project/vllm/pull/42285)).

**Data parallelism:** the P2P tier supports `--data-parallel-size` N > 1 when
each pod is a complete DP group (the per-pod DP deployment), or a multi-pod
(wide-EP) group with compensated socket bases (below).

- vLLM gives each DP replica its own P2P listener and offload region:
  replica `i` serves on `<p2pConnectorPort>+i`, where `i` is the
  **global** `data_parallel_index`
  ([PR #47636](https://github.com/vllm-project/vllm/pull/47636),
  [PR #47987](https://github.com/vllm-project/vllm/pull/47987)). Engines
  without those changes bind every replica to the same
  `POD_IP:<p2pConnectorPort>`, and DP > 1 fails at engine startup.
- EPP sets the port of `x-llm-d-kv-cache-prefill-p2p-host-port` and the source's
  `remote_port` to the `p2p-source-producer`'s `p2pConnectorPort` + `r`, where
  `r` is the endpoint's position in the pool's target ports. The sidecar copies
  both ports and derives none.
- The endpoint port encodes the pod-local rank, which matches the global
  index only when the pod is a whole DP group. Multi-pod DP groups (for
  example LWS wide-EP, where pod `k`'s replicas hold global indices
  `k*N..k*N+N-1` behind the same serving ports) must compensate the
  configured socket base ports per pod; see the wide-EP example below.
- Every replica maps its own offload region, so the pod's `/dev/shm` must
  exceed N x `cpu_bytes_to_use`.

**Wide-EP (multi-pod DP groups):** vLLM adds the **global**
`data_parallel_index` to the configured P2P and KV-events base ports, while
the router addresses an engine by pod IP plus **pod-local** rank. Each pod
must therefore subtract its global start rank from both configured bases so
every pod binds the same pod-local ranges and the serving-port offset again
names the target rank. In an LWS template with `DP_SIZE_LOCAL` ranks per
pod:

```bash
START_RANK=$(( ${LWS_WORKER_INDEX:-0} * DP_SIZE_LOCAL ))
P2P_BASE=$((7777 - START_RANK))
KV_EVENTS_BASE=$((5557 - START_RANK))
```

`P2P_BASE` is the P2P secondary tier port:

```json
"secondary_tiers": [{"type": "p2p", "host": "${POD_IP}", "port": ${P2P_BASE}}]
```

`KV_EVENTS_BASE` is the KV-events publisher endpoint
(`"endpoint": "tcp://*:${KV_EVENTS_BASE}"`), so the EPP's per-rank
subscribers (`precise-prefix-cache-producer` dials
`podDiscoveryConfig.socketPort` + rank index) reach each rank's socket.
With `DP_SIZE_LOCAL: 8` every pod binds P2P `7777-7784`, KV events
`5557-5564`, and serving `8000-8007`. Only the socket bases are
compensated; `data_parallel_index` and the global rank carried in KV-event
batches are unchanged.

Pools of [rank endpoints](data-parallel-ranks.md), where one port serves
several ranks and `--data-parallel-start-rank-label` gives the EPP each
pod's global ranks, keep vLLM's default bases on every pod: the EPP's
KV-event subscribers and the `p2p-source-producer`'s P2P ports add the
global rank to the configured base, as vLLM does.

### vLLM gRPC Inference Routes

The sidecar serves vLLM gRPC requests on `/vllm.Inference/Generate` and
`/vllm.Inference/GenerateStream` over cleartext HTTP/2 (H2C) or TLS HTTP/2. On
disaggregated paths, the sidecar strips client `kv.kv_transfer_params` and
`kv.ec_transfer_params` from `GenerateRequest` and writes connector parameters
into `GenerateRequest.kv`. The sidecar sends unary `/vllm.Inference/Generate`
requests to encode and prefill workers with `max_new_tokens` set to 1. The
decode worker receives the client method path and streams or returns the
response.

For raw media, the sidecar sends the client prompt and all media items in
one encode request with `response.prompt_token_ids` and
`response.prompt_media` enabled. The prepared prompt consists of the expanded
`PromptInfo.token_ids` and `PromptInfo.media` with CPU-only kwargs.

For preprocessed features, the sidecar sends one encode request per item
with the first prompt token and the item's placeholder tokens. It requests
only `response.prompt_media`, restores each returned item's original offset,
and keeps the client's expanded token IDs.

Prefill, or decode without a prefiller, receives the prepared prompt without
`media_io_kwargs`. The sidecar falls back to the client prompt and full media
and logs at `V(DEFAULT)` in these cases.

- A raw media response lacks token IDs or media, or a per-item response
  fails to return exactly one item of the original length.
- `ec-nixl` lacks a non-empty descriptor for any `features.identifier`.
  The worker receives the available descriptors and encodes the missing items.
- `ec-mooncake` cannot match each prepared item to a transfer and a
  non-empty descriptor by `features.identifier`. With full media, the worker
  receives transfer parameters only if the encoders reported a non-empty
  descriptor for every item.

After prefill, decode receives no `ec_transfer_params`. In `nixlv2` pull
mode, the sidecar treats a non-empty `remote_block_ids` list as full KV
coverage and reuses the prepared prompt without `media_io_kwargs`. Even on
a full KV hit, vLLM recomputes the last prompt token to sample the next
token. If that token needs a media embedding or prefill returns no block
IDs, the sidecar falls back to full media and logs at `V(DEFAULT)`.

With MoRI-IO write mode, `mooncake`, `offloading`, or `shared-storage`,
decode after prefill always receives the client prompt and full media.
When encode does not run, both prefill and decode use the client input.

Decode workers started with `--language-model-only --enable-mm-embeds` reject
full media and require a prepared prompt. After prefill they also require
`nixlv2` pull mode. The sidecar selects the prepared prompt from the encoder
response alone. Run prefill and decode workers on a vLLM version at least as
new as the encoder's and upgrade them before the encoder.

With `shared-storage` over gRPC, the sidecar always runs prefill before decode
because `GenerateRequest` has no `cache_hit_threshold` field. For sequential
gRPC connectors (`nixlv2`, `offloading`, and `shared-storage`), the sidecar
rewrites `FinishInfo.num_cached_tokens` on the terminal decode frame with the
prefiller count.

### General Sidecar Flags

The sidecar's serving TLS flags are shared with the EPP and the coordinator and are
documented in [TLS](tls.md). `--enable-tls` and `--tls-insecure-skip-verify` configure
the sidecar's outbound connections to the encode, prefill and decode stages.

| Flag                              | Env var                     | Values                                                          | Default        | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| --------------------------------- | --------------------------- | --------------------------------------------------------------- | -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--enable-tls`                    | —                           | `prefiller`, `decoder`, `encoder` (comma-separated or repeated) | none           | Enable TLS for the specified stages. Example: `--enable-tls=prefiller,decoder`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `--tls-insecure-skip-verify`      | —                           | `prefiller`, `decoder`, `encoder` (comma-separated or repeated) | none           | Skip TLS certificate verification for the specified stages. Example: `--tls-insecure-skip-verify=prefiller`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `--enable-prefiller-sampling`     | `ENABLE_PREFILLER_SAMPLING` | `true` / `false`                                                | `false`        | If true, the prefill instance is selected randomly from the provided prefill host values.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `--prefiller-path-rewrite`        | —                           | `exact:<from>=<to>` or `prefix:<from>=<to>`, repeatable         | none           | Rewrite the path of prefill requests, for a prefill endpoint behind a proxy that routes only its own paths. `exact` matches only the path `<from>` and replaces it with `<to>`; `prefix` matches `<from>` and every path under it, by path element (`/v1` matches `/v1/chat/completions` but not `/v10`), and replaces that prefix with `<to>`. The types follow the Kubernetes Ingress `pathType`. `<from>` and `<to>` are decoded paths: `<from>` is compared with the request's decoded path and `<to>` is percent-encoded where needed when the request is sent, so write both without percent-encoding (`/` rather than `%2F`); neither may contain `?` or `#`. Rules apply in order and the first match wins, so list specific rules before broader ones; a rule that an earlier one always matches is accepted but never applies. A request no rule matches keeps its path, the query string is kept, and decode requests are unchanged. YAML: `prefiller-path-rewrites: [{type: Exact, from: ..., to: ...}]`. Example: `--prefiller-path-rewrite=exact:/v1/chat/completions=/v1/projects/P/locations/L/endpoints/E/chat/completions`. |
| `--enable-ssrf-protection`        | —                           | `true` / `false`                                                | `false`        | Enable SSRF protection using InferencePool allowlisting. See [SSRF Protection](#ssrf-protection).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `--tracing`                       | —                           | `true` / `false`                                                | `false`        | Enable OpenTelemetry tracing. See [Sidecar Tracing](#sidecar-tracing).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `--enable-tool-calling-telemetry` | —                           | `true` / `false`                                                | `false`        | Observe tool-calling request fields. Traces and the metrics listener are configured separately.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `--metrics-port`                  | —                           | port                                                            | `0` (disabled) | Serve Prometheus `/metrics` on this port. See [P/D sidecar metrics](metrics.md#pd-sidecar).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `--health-path`                   | —                           | clean path (e.g. `/proxy/health`)                               | `/health`      | HTTP path for the sidecar's own `GET`/`HEAD` health check (`200 OK`). Set a path other than `/health` so `GET`/`HEAD` `/health` passes through to the local decoder model server (update any Kubernetes probes on the sidecar container to match). Do not use a path the model server serves, such as `/metrics`, which the sidecar would then answer instead. The inference paths the sidecar serves are rejected. YAML: `health-path`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |

### Sidecar Tracing

With `--tracing`, the sidecar exports spans under the service name `llm-d-disagg-sidecar`. It
continues the W3C trace context of the incoming request and propagates it on its outbound requests
to the model servers, so EPP, sidecar, and model server spans share one trace when the model server
also exports traces.

The sidecar's spans carry the same `llm_d.epp.fairness.id` and `llm_d.epp.fairness.source` as the
EPP request spans. On sampled traces the EPP sends the pair in `x-llm-d-epp-fairness-id` and
`x-llm-d-epp-fairness-source`, replacing any client copy; otherwise it removes client copies. The
sidecar reads both before opening its server span and removes them before forwarding, so the model
server never sees them. A missing, partial, or unrecognised pair is recorded as `default-flow` with
source `default`. The headers record where the EPP resolved the identity, not who sent the request:
keep the sidecar reachable only through the EPP, since a caller that bypasses it can set them. When
the EPP routes straight to a model server without a sidecar, the model server receives the pair on
sampled traces.

The exporter is configured with the standard OpenTelemetry environment variables:

| Env var                                                             | Default                                                      | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| ------------------------------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` | Plaintext `localhost:4317` (gRPC) or `localhost:4318` (HTTP) | Collector endpoint. The loopback default applies only when no endpoint, insecure, or certificate variable is set.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `OTEL_EXPORTER_OTLP_PROTOCOL`, `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL` | `grpc`                                                       | `grpc` or `http/protobuf`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `OTEL_TRACES_EXPORTER`                                              | `otlp`                                                       | `otlp`, `console` (pretty-printed spans on stdout), or `none`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `OTEL_TRACES_SAMPLER`                                               | `parentbased_traceidratio`                                   | `always_on`, `always_off`, `traceidratio`, `parentbased_always_on`, `parentbased_always_off`, or `parentbased_traceidratio`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `OTEL_TRACES_SAMPLER_ARG`                                           | `0.1`                                                        | Sampling ratio in `[0, 1]` for the `traceidratio` samplers.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `OTEL_TRACES_ENABLED_SCOPES`                                        | unset (all scopes)                                           | Comma-separated instrumentation scopes to trace, such as `llm-d-router/pkg/epp/handlers`. Names match exactly and case-sensitively; each package's scope name is its `TracerScope` constant under `pkg/`, such as `pkg/kvcache/constants.go`. Read once at startup. Spans from other scopes are dropped. Their children attach to the nearest enabled ancestor, which can be the remote parent from an incoming `traceparent` header, or start a new trace when there is none. The HTTP server and client spans from `otelhttp` are not filtered. `Tracer()` with no scope uses the default `llm-d-router` scope, as the sidecar NIXL parallel-leg spans do, so list it too to keep those spans. This variable is specific to llm-d-router. |
| `OTEL_SERVICE_NAME`, `OTEL_RESOURCE_ATTRIBUTES`                     | —                                                            | Override the service name and add resource attributes such as `k8s.pod.name`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |

### SSRF Protection

The sidecar connects to the addresses in the `x-llm-d-prefiller-host-port` and
`x-llm-d-encoder-hosts-ports` request headers, and tells vLLM to pull cached KV blocks
from the `x-llm-d-kv-cache-prefill-p2p-host-port` request header and from the
`remote_host` in the request body's `kv_transfer_params.remote_kv_source`.
With `--enable-ssrf-protection=false` the sidecar does not check these addresses and
logs a warning at startup. A client that can set the headers or the body field
chooses the target. That includes any client that reaches the sidecar port without
going through the EPP. Behind the EPP, client values of the headers are dropped on
ingress. A client-supplied `remote_kv_source` is not: `p2p-source-producer` overwrites
it when it writes a source, and otherwise it reaches vLLM on the decode-only path.

Set `--enable-ssrf-protection=true` in deployments reachable by untrusted
clients. The sidecar then accepts a prefill or encoder target only when it is the
IP or name of a pod selected by the InferencePool on one of the pool's target
ports. A pod in the `Failed` or `Succeeded` phase is not a target.
The prefill P2P address and the KV cache source are checked by host alone,
since the `OffloadingConnector` P2P tier port is not a pool target port. A request
with a disallowed prefill target or prefill P2P address is rejected with `403`,
disallowed encoder targets are dropped from the request, and a disallowed KV
cache source is dropped and the request proceeds without a pull.

Enabling the flag requires:

- `--inference-pool=<namespace>/<name>`, or the `INFERENCE_POOL` environment
  variable. A value without a namespace refers to the `default` namespace. The
  sidecar does not start when the pool is not set.
- `--pool-group` (default `inference.networking.k8s.io`), the Kubernetes API
  group of the InferencePool. Only `inference.networking.k8s.io` is supported.
- `list` and `watch` permissions on `inferencepools` and on `pods` in the
  InferencePool's namespace, granted to the service account of the decode pods:

  ```yaml
  apiVersion: rbac.authorization.k8s.io/v1
  kind: Role
  metadata:
    name: pd-sidecar-ssrf-protection
  rules:
    - apiGroups: ["inference.networking.k8s.io"]
      resources: ["inferencepools"]
      verbs: ["list", "watch"]
    - apiGroups: [""]
      resources: ["pods"]
      verbs: ["list", "watch"]
  ```

  Without the `inferencepools` permissions the sidecar does not start serving.
  Without the `pods` permissions the allowlist stays empty and every request
  with a prefill target is rejected.

#### Restrict access to the sidecar port

The allowlist checks the target of a request. It does not check who sent the
request. A `NetworkPolicy` on the decode pods closes the sidecar port to every
peer that has no reason to call it. Apply one whether or not the allowlist is
on. It is the only control available when the allowlist cannot be enabled, for
example when the decode pods mount no service account token.

Allow ingress on the sidecar port only from the gateway data plane pods and the
EPP pods. The EPP scrapes the decode pods' `/metrics` through the sidecar port
when the InferencePool target port is the sidecar port. Add the coordinator
when the deployment runs one, and the monitoring namespace when Prometheus
scrapes the sidecar port directly. Adjust the selectors to the labels of the
deployment:

```yaml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: pd-sidecar-ingress
spec:
  podSelector:
    matchLabels:
      llm-d.ai/role: decode
  policyTypes: ["Ingress"]
  ingress:
    - from:
        - namespaceSelector:
            matchLabels:
              kubernetes.io/metadata.name: <gateway namespace>
          podSelector:
            matchLabels:
              <gateway data plane pod label>
        - podSelector:
            matchLabels:
              llm-d-router-gateway: <router release name>
      ports:
        - port: 8000
          protocol: TCP
```

The prefill pods do not call the decode sidecar, so they need no entry. The
sidecar calls the prefill pods and the local engine, and egress stays open.

### Connector-Specific Flags

| Connector                      | Flag                        | Env var                   | Default          | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| ------------------------------ | --------------------------- | ------------------------- | ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `mooncake`                     | `--mooncake-bootstrap-port` | `MOONCAKE_BOOTSTRAP_PORT` | `8998`           | Port used to query the Mooncake bootstrap endpoint on prefill pods. Corresponds to vLLM's `VLLM_MOONCAKE_BOOTSTRAP_PORT`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `ec-mooncake`                  | `--ec-mooncake-port`        | `EC_MOONCAKE_PORT`        | `14579`          | Port the EC consumer (the prefiller, or the local decoder when the request has no prefiller) listens on for Mooncake EC control messages. Corresponds to `ec_port` in vLLM's `ECTransferConfig`. `--data-parallel-size > 1` is rejected.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `ec-mooncake`                  | `--ec-mooncake-pod-ip`      | `POD_IP`                  | —                | Address of the local decoder as encoder pods reach it, named to the encoders as the EC consumer when a request has no prefiller.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `sglang`                       | —                           | `SGLANG_BOOTSTRAP_PORT`   | `8998`           | Port used for the SGLang bootstrap endpoint on prefill pods.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `nixlv2`                       | `--enable-p2p-pull`         | —                         | `false`          | Declare the OffloadingConnector P2P tier available for cached-prefix pulls when the PD connector is NIXLv2, i.e. the engines run `MultiConnector(NixlConnector + OffloadingConnector)`. NIXL moves KV prefill to decode while the OffloadingConnector pulls the cached prefix named by the request body's `kv_transfer_params.remote_kv_source`. Rejected at startup with any other connector; `offloading` provides the tier natively and needs no flag.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `nixlv2`, `mooncake`, `sglang` | `--prefill-timeout`         | —                         | `0` (no timeout) | Timeout for the first prefill attempt and for each retry separately. An attempt that times out before the prefill response arrives is retried under `--prefill-max-retries`. When the last attempt times out, the sidecar answers `504` with `x-llm-d-failed-stage: prefill`. `mooncake` and `sglang` send decode alongside prefill and do not retry prefill: a prefill that times out before the client response starts also cancels decode, which would otherwise wait for KV until the engine's own KV-wait timeout, and the client gets the same `504`. Set the timeout above the longest prefill a healthy pod takes for the largest admitted prompt. Keep the total of all attempts and backoffs below the gateway's route timeout: when the gateway gives up first, the sidecar sees a client disconnect and records no prefill failure. Adding `504` to the `endpoint-health-filter`'s `responseFailureCodes` lets the EPP eject a prefill pod that keeps timing out; with a timeout below a healthy pod's prefill time, it also ejects that pod. Not applied with `--moriio-parallel-dispatch`. |
| `nixlv2`                       | `--decode-header-timeout`   | —                         | `0` (no timeout) | Timeout for the decoder's response headers on a streaming HTTP request, counted from when decode is sent after prefill completes. An OpenAI-compatible server sends the headers of a streaming response when it accepts the request, before its engine produces a token, so a decoder that sends none in time is hung: the sidecar cancels decode and answers `504` with `x-llm-d-failed-stage: decode`, which `endpoint-health-filter` counts against the decode endpoint. The response body that follows the headers is not bounded. Non-streaming and gRPC requests, MoRI-IO parallel dispatch, and every request when `--decode-chunk-size` is set are not bounded. Set it above the longest time a healthy decoder takes to accept a request.                                                                                                                                                                                                                                                                                                                                                       |

---

## References

- vLLM: [Disaggregated Prefill](https://docs.vllm.ai/en/latest/features/disagg_prefill/)
- vLLM: [Encode Prefill Decode Disaggregation Design](https://docs.google.com/document/d/1aed8KtC6XkXtdoV87pWT0a8OJlZ-CpnuLLzmR8l9BAE/edit?tab=t.0#heading=h.9xkkijtnbbje)
- vLLM: [Disaggregated Encoder](https://docs.vllm.ai/en/latest/features/disagg_encoder/)
- vLLM: [[RFC]: Prototype Separating Vision Encoder to Its Own Worker](https://github.com/vllm-project/vllm/issues/20799)
- vLLM: [Encoder Disaggregation for Scalable Multimodal Model Serving](https://vllm.ai/blog/vllm-epd)
- Mooncake: [MooncakeConnector Usage Guide](https://github.com/vllm-project/vllm/blob/main/docs/features/mooncake_connector_usage.md)
- vLLM: [OffloadingConnector / P2P secondary tier (PR #42285)](https://github.com/vllm-project/vllm/pull/42285)
