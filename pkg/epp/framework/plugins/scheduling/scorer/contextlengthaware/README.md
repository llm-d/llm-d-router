# Context Length Aware Scorer

**Type:** `context-length-aware`

Routes inference requests based on a token count, with optional filtering.
Scoring is always applied; filtering is off by default. The routing length is
the total prompt length unless `reusableTokensProducerName` enables P2P cache
subtraction. With the default label, a multi-prompt request routes on its
longest prompt, as described in [Token Counting](#token-counting).
`includeMaxOutputTokens` adds the requested output cap.

**Use Cases:**
- Route short prompts to pods with smaller GPU memory.
- Direct long-context requests to specialized high-memory pods.
- Optimize performance by matching workload characteristics to hardware capabilities.
- Support heterogeneous deployments with different GPU configurations.

Each pod declares its range via the `label` parameter (default:
`"llm-d.ai/context-length-range"`), formatted as `"min-max"` (e.g.
`"0-2048"`).

Scoring rules:
- **In-range match (0.3–1.0]:** Higher scores for tighter/more specific ranges; lower scores for very wide generalist ranges. Always strictly above `0.3`.
- **Out-of-range fallback [0.0–0.3):** Pods are ranked by proximity to the request (e.g. a 9000-token request prefers a pod with `max=8192` over `max=2048`).
- **Neutral score (0.5):** Pods without the configured range label.

When `enableFiltering` is `true`, pods whose range does not contain the
request's routing length are also filtered out.

With filtering enabled and a positive `escapeProbability`, filtering behaves as
described above while a labeled range matches. When no labeled range matches,
each escape-enabled instance draws once per scheduling profile run to decide
whether to also admit all available endpoints in longer ranges. Configure only
one escape-enabled instance per scheduling profile so the draw applies once per
run; draws are independent across instances and profiles.
Requests cannot escape to shorter ranges. Zero preserves default filtering and
one always permits upward escape.
Unlabeled endpoints and endpoints without metadata remain eligible, including
when no labeled match exists and escape is not selected.
Invalid range labels are excluded. Escape is not restricted to an adjacent range.
Label every candidate when the escape policy must govern every destination.

Place this plugin after availability filters. It only selects among candidates
it receives and does not restore endpoints removed by an earlier filter.

#### Pod Label Format

```yaml
metadata:
  labels:
    llm-d.ai/context-length-range: "0-2048"   # min-max token count supported by this pod
```

**Parameters:**
- `label` (string, optional, default: `"llm-d.ai/context-length-range"`): Pod label key carrying the `"min-max"` range.
- `enableFiltering` (bool, optional, default: `false`): Also act as a filter, removing out-of-range pods before scoring.
- `escapeProbability` (float64, optional, default: `0`): Probability in `[0,1]` of allowing longer ranges when no labeled match remains. Only applies with `enableFiltering: true`.
- `reusableTokensProducerName` (string, optional): Name of the
  `p2p-source-producer` instance whose `ReusablePrefixTokens` request attribute
  is subtracted from the total prompt length. Requires a `label` other than
  `llm-d.ai/context-length-range`. Empty disables cache subtraction.
- `includeMaxOutputTokens` (bool, optional, default: `false`): Add the
  request's output token cap to the routing length. See
  [Output token reservation](#output-token-reservation). Cannot be combined
  with `reusableTokensProducerName`.

**Configuration Example:**
```yaml
plugins:
  - type: context-length-aware
    name: context-router
    parameters:
      label: "llm-d.ai/context-length-range"
      enableFiltering: false
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: context-router
        weight: 8
```

#### Token Counting

Reads per-prompt tokens from `request.Body.TokenizedRequest`. A
`token-producer` populates this data and is auto-created with the
tokenizer-free `estimate` backend when none is configured.

A request can carry several prompts, for example a `/v1/completions` prompt
array. The default label `llm-d.ai/context-length-range` describes the context
length a pod supports, and the model server checks each prompt against its
maximum model length separately, so with that label the routing length is the
token count of the longest prompt. Any other label, such as a prefill work
range or an accelerator capability range, routes on the total across prompts.

When `reusableTokensProducerName` is configured, the plugin requires the
name-bound attribute from that `p2p-source-producer`. Missing request data at
runtime leaves the total prompt length unchanged. This includes requests for
which the producer finds no pullable source. The default configuration does
not consume this attribute.

#### Output Token Reservation

vLLM before v0.32, and SGLang unless started with `--allow-auto-truncate`,
reject a request whose prompt plus requested output exceeds the maximum model
length. Under P/D the prefill leg runs with a one-token output budget, so such
a request completes prefill and then fails on decode.

vLLM v0.32 and later shorten the output budget to the room left after the
prompt and serve the request. They reject only a prompt or an output cap that
alone exceeds the maximum model length. With these servers the reservation
rejects requests that the pod would serve with fewer output tokens, so enable
it only for servers that reject the overflow.

With `includeMaxOutputTokens: true`, the output cap that the request parser
normalizes across APIs (for example `max_completion_tokens` or `max_tokens`
for Chat Completions and `max_output_tokens` for Responses) is added to the
routing length: the longest prompt under the default label, the total across
prompts otherwise. With `enableFiltering`, a pod is removed when that length
exceeds its range maximum, so set each range maximum to at most the pod's
maximum model length (vLLM `--max-model-len`, SGLang
`--context-length`). If the filter removes every decode pod, the
EPP returns 503 and no pod receives the request. The longer routing length
also moves requests into higher ranges for scoring.

A request without a cap reserves nothing. vLLM `/v1/completions` defaults
`max_tokens` to 16, so such a request within 16 tokens of the limit still
reaches a pod, and vLLM before v0.32 rejects it there.

Configure the reservation in the decode profile, or in the only profile when
P/D is not used. Prefill pods need room for the prompt and one output token.
Without P/D a server that rejects the overflow returns 400 before doing any
work, so the reservation there only adds routing to a pod with room. When no
pod has room the EPP returns 503, which clients that retry 5xx responses will
retry.

Sidecar chunked decode (`--decode-chunk-size`) sends each chunk with a smaller
output budget, so it can complete a Chat Completions request whose prompt plus
cap exceeds the limit when generation stops early. The reservation rejects
such a request with 503.

The prompt length comes from the `token-producer`, and filtering against the
maximum model length needs an exact count. When no `token-producer` is
configured, the auto-created `estimate` backend approximates 4 bytes per
token, so the filter can reject a request that fits. With the `vllm` backend,
set `vllm.prefillOnly: true`; otherwise a renderer before vLLM v0.32 with the
same maximum model length rejects the requests this filter should catch, no
token count is published, and the routing length is the output cap alone.

```yaml
plugins:
  - type: token-producer
    parameters:
      modelName: meta-llama/Llama-3.1-8B-Instruct
      vllm:
        url: http://vllm-render:8000
        prefillOnly: true
  - type: decode-filter
  - type: max-score-picker
  - type: context-length-aware
    name: decode-context-fit
    parameters:
      enableFiltering: true
      includeMaxOutputTokens: true
schedulingProfiles:
  - name: decode
    plugins:
      - pluginRef: decode-filter
      - pluginRef: decode-context-fit
      - pluginRef: max-score-picker
```

A decode pod started with `--max-model-len 8192` carries the label
`llm-d.ai/context-length-range: "0-8192"`.

#### P2P Cache-Aware Prefill Work

The named [P2P source producer](../../../requesthandling/dataproducer/p2psource/README.md)
publishes a request-wide reusable-prefix floor `G` from confirmed CPU-tier
cache data. The context-length-aware plugin uses:

```text
routingLength = 0                              when totalPromptTokens is 0
routingLength = max(1, totalPromptTokens - G) otherwise
```

Missing floor data leaves a known total unchanged.

Let `S` be the confirmed prefix on the sampled source, `D` be
`minCachedTokenDelta`, and `newTokens` be the prompt tokens after that prefix.
For a positive floor and a follow-up with positive `newTokens`:

```text
totalPromptTokens = S + newTokens
G = S - D + 1
routingLength = newTokens + D - 1
```

The delta is part of the routed work. If P-short is intended to accept at most
`N` new tokens, its work-range ceiling must be at least `N + D - 1`; a ceiling
of `N` is sufficient only when `D` is `1`. Start the next work range above the
adjusted ceiling.

The routing length is a conservative upper bound under the producer's cache
snapshot. Every destination, including P-short, must still support the
request's full logical sequence because cache state can change and a transfer
can fail.

Use cache subtraction only in the prefill scheduling profile. Use a separate
work-range label such as `llm-d.ai/prefill-work-range`; the default
`llm-d.ai/context-length-range` describes the logical context length supported
by a pod. Label every candidate in the prefill profile because unlabeled pods
are retained by filtering as general-purpose candidates.

Configure `p2p-cache-source` as shown in the
[producer configuration](../../../requesthandling/dataproducer/p2psource/README.md#configuration).
Its `prefillProfileName` names the profile selected by `disagg-profile-handler`, which is
also the profile that references the work classifier. Unset, it follows the scheduling
result.
The profile's picker is omitted here. Threshold parameters for the gate are
described in the
[prefix-cache-affinity-filter README](../../filter/prefixcacheaffinity/README.md).

```yaml
plugins:
  - type: prefix-cache-affinity-filter
    name: cache-load-gate
    parameters:
      prefixMatchInfoProducerName: precise-cache
      inFlightLoadProducerName: inflight-load
  - type: context-length-aware
    name: prefill-work-router
    parameters:
      label: llm-d.ai/prefill-work-range
      enableFiltering: false
      reusableTokensProducerName: p2p-cache-source
schedulingProfiles:
  - name: prefill
    plugins:
      - pluginRef: cache-load-gate
      - pluginRef: prefill-work-router
```

Score mode (`enableFiltering: false`) is what makes this composition work.
`prefix-cache-affinity-filter` keeps a follow-up on the pod already holding its
prefix while that pod's predicted delay stays under the configured penalty, and
releases the request to the work classifier once the delay exceeds it. Scoring
then ranks the short-work class first without removing the holder, so the
scheduler can still choose it.

Filter mode cannot sit behind a sticky filter. A cached follow-up has a small
routing length, so the work-range filter drops a P-long holder whose range
starts above it; when the affinity filter has already narrowed the candidates to
that holder, the prefill profile returns no endpoints and
`disagg-profile-handler` schedules decode only. Filter mode without the affinity
filter has the opposite cost: every cached follow-up migrates, including when
the holder is idle and the transfer buys nothing.

The producer and serving pods must satisfy the
[deployment requirements](../../../requesthandling/dataproducer/p2psource/README.md#deployment-requirements).
With `D = 1`, a short-work class for up to 8192 new tokens can use:

```yaml
metadata:
  labels:
    llm-d.ai/prefill-work-range: "0-8192"
    llm-d.ai/context-length-range: "0-131072"
```

P-long candidates can use `llm-d.ai/prefill-work-range: "8193-131072"` while
retaining the same logical context range. For larger `D`, raise the short
ceiling and the long lower bound by `D - 1`.

**Example — Scorer with token-producer:**
```yaml
plugins:
  - type: token-producer
    parameters:
      modelName: meta-llama/Llama-3.1-8B-Instruct
      vllm:
        url: http://localhost:8000
  - type: context-length-aware
    parameters:
      label: llm-d.ai/context-length-range
  - type: load-aware-scorer
  - type: max-score-picker
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: context-length-aware
        weight: 3
      - pluginRef: load-aware-scorer
        weight: 1
      - pluginRef: max-score-picker
```

**Example — Scorer with filtering enabled:**
```yaml
plugins:
  - type: context-length-aware
    parameters:
      enableFiltering: true
      label: llm-d.ai/context-length-range
  - type: max-score-picker
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: context-length-aware
      - pluginRef: max-score-picker
```

**Example Pod Labels:**
```yaml
apiVersion: v1
kind: Pod
metadata:
  name: vllm-short-context
  labels:
    llm-d.ai/context-length-range: "0-2048"
---
apiVersion: v1
kind: Pod
metadata:
  name: vllm-long-context
  labels:
    llm-d.ai/context-length-range: "2048-8192"
```

#### Static GPU and MIG capability ranges

Use this plugin's configurable `label` to route by static accelerator profiles.
A separate accelerator scorer would apply the same token-count signal twice.
Configure one instance in a scheduling profile, using ranges measured for the
model and accelerator configuration deployed on each endpoint.

```yaml
plugins:
  - type: context-length-aware
    name: accelerator-router
    parameters:
      label: llm-d.ai/accelerator-capability-range
      enableFiltering: true
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: accelerator-router
        weight: 3
```

For example, label a smaller MIG profile with
`llm-d.ai/accelerator-capability-range: "0-2048"` and a larger profile with
`llm-d.ai/accelerator-capability-range: "2049-8192"`. These ranges are inclusive
and illustrative, not hardware memory limits. Unlabeled endpoints still pass
filtering and receive a neutral score, so label every endpoint when the range
must be enforced.

This uses the token producer's prompt length, including any image-token
estimates supplied by its backend. It does not inspect GPU model, MIG layout,
free memory, or DCGM metrics, and a token estimate alone does not guarantee a
request fits in accelerator memory. Use `enableFiltering: false` when the ranges
express a preference instead of a strict eligibility rule.

#### Probabilistic upward escape

This example uses the Alpha `utilization-filter` plugin. Start the EPP with
`--allow-experimental-plugins` to enable it.

```yaml
plugins:
- type: utilization-detector
- type: utilization-filter
  name: available
  parameters:
    fallbackOnEmpty: false
    conditions:
    - metric: waiting-queue
      maxValue: 1
- type: context-length-aware
  name: context-router
  parameters:
    label: llm-d.ai/context-length-range
    enableFiltering: true
    escapeProbability: 0.1
- type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: utilization-detector
  - pluginRef: available
  - pluginRef: context-router
  - pluginRef: max-score-picker
```

The detector is placed before the length filter so default injection does not
append it afterward. The same ordering applies to a custom saturation detector
that implements Filter. Scoring rules apply to the surviving endpoints.
