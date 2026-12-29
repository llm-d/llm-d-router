# P2P Source Producer Plugin

**Type:** `p2p-source-producer`

Selects a peer that can supply the most cached prompt prefix and writes it into the
request body as `kv_transfer_params.remote_kv_source`, so the pod computing the prefix
pulls it over the vLLM `OffloadingConnector` P2P tier instead of recomputing it. The same
peer goes on the `x-llm-d-kv-cache-source-p2p-host-port` request header, and the prefill
pod's P2P tier address on `x-llm-d-kv-cache-prefill-p2p-host-port`. Source selection runs in
the `DataProducer` phase before scheduling; the body field and the headers are written
in `PreRequest`, after the computing endpoint is known.

The plugin consumes per-endpoint `PrefixCacheMatchInfo` from an approximate or
precise prefix-cache producer. It samples among endpoints within one block of
the largest eligible prefix, weighted by `1/(1+waiting queue)` and a
request-ID hash. This spreads pulls across replicas that hold nearly identical
prefixes. After scheduling, the source is written only when the sampled source
out-caches the computing endpoint by at least `minCachedTokenDelta` tokens. The
computing endpoint is the prefill profile's target when that profile has one, and the
primary profile's target otherwise. A source that is itself one of that profile's
selected endpoints is never written: with `maxNumOfEndpoints` above `1` the routing
layer may serve the request from any of them.

## Outputs

- `kv_transfer_params.remote_kv_source` in the request body, when the source is kept:
  a fresh `kv_request_id`, the source's `remote_host` and its P2P tier `remote_port`.
  The field is the form vLLM reads. It is not written when the body already carries
  `kv_transfer_params.remote_prefiller`: such a body is a decode request that already
  pulls the prompt from a prefill pod, so a source next to it would be pointless.
- `x-llm-d-kv-cache-source-p2p-host-port` on the request headers, in the same step as the
  body field, as the source's `host:P2P port`.
- `x-llm-d-kv-cache-prefill-p2p-host-port` on the request headers, whenever the prefill
  profile has a target, as the prefill pod's `host:P2P port`. The sidecar builds the
  decode request's `remote_prefiller` from it. The prefill pod's serving address,
  `x-llm-d-prefiller-host-port`, is the `disagg-profile-handler`'s output and is not
  written here.
- The `P2PSourceDecision` request attribute carries the outcome, endpoint role, prefix match key
  and predicted pull length. Prefix outcome metrics use it to attribute recovery. A paired
  `prefix-cache-affinity-filter` uses it to report the joint decision.

A P2P tier port is `p2pConnectorPort` plus the endpoint's data parallel rank, the
position of its port in the pool's target ports. See
[the sidecar KV connector flag](../../../../../../../docs/disaggregation.md#kv-connector---kv-connector) for the vLLM side.

## Reusable Prefix Floor

Per-tier cache data distinguishes the source's pull-servable CPU blocks from
its GPU-only blocks. For a sampled source with a confirmed contiguous CPU
prefix, the plugin publishes a name-bound `ReusablePrefixTokens` floor for
scheduling consumers. Let `S` be that prefix length and `D` be
`minCachedTokenDelta`:

```text
G = max(0, S - D + 1)
```

The attribute is omitted when `G` is zero.

The [`ReusablePrefixTokens` type](../../../datalayer/attribute/prefix/data_types.go)
defines the local-or-pull invariant that scheduling consumers rely on.

Tierless approximate match data remains eligible for source selection because
it can still identify a likely source. It does not confirm a CPU-tier prefix,
so it does not publish `ReusablePrefixTokens` for scheduling. A
[`context-length-aware`](../../../scheduling/scorer/contextlengthaware/README.md)
consumer leaves the total prompt length unchanged when no confirmed floor is
available.

## Parameters

- `prefixMatchInfoProducerName` (string, optional): Name of the prefix-cache producer instance that supplies `PrefixCacheMatchInfo`. Empty selects the default unnamed producer.
- `minCachedTokenDelta` (int, optional, default: `1`): Minimum cached-token advantage required to write the source. Must be `>= 1`. Higher values avoid transfers for prefixes that are cheap to recompute.
- `dropPulledCopies` (bool, optional, default: `false`): Asks the engine to drop the CPU copies a request pulled from a peer when the request finishes. See [Dropping pulled CPU copies](#dropping-pulled-cpu-copies).
- `prefillProfileName` (string, optional): P/D disaggregation prefill profile containing the endpoint that computes the prefix. Unset follows the prefill profile name in the scheduling result, then `prefill`. An explicit name must match a configured scheduling profile. If the profile has no target, the primary profile target is used. See [Prefill profile name](#prefill-profile-name).
- `p2pConnectorPort` (int, optional, default: `7777`): `OffloadingConnector` P2P tier port of data parallel rank 0 on every endpoint; rank `r` listens on `p2pConnectorPort + r`, which must stay within 1-65535: an endpoint beyond that is skipped as a source, and a request to a prefill endpoint beyond it fails. Must match the P2P tier's configured port.
- `costModel` (object, optional): When set, the source is written only when the pull's gain exceeds its cost, evaluated after the `minCachedTokenDelta` floor. Omitted, the fixed-delta decision applies. See [Cost model](#cost-model).
- `trackInFlightPulls` (bool, optional, default: `false`): Counts the pulls this producer has directed at each source endpoint and the prompt tokens they pull, and exports them as the `llm_d_epp_p2p_inflight_pulls` and `llm_d_epp_p2p_inflight_pull_tokens` gauges. See [In-flight pulls](#in-flight-pulls).
- `pullPressureTokens` (int, optional, default: `0`): Requires `trackInFlightPulls`, and is rejected with `costModel`, which has `pullWaitMicrosecondsPerToken`. A source is sampled with weight `1/(1 + waiting queue + ranked pull tokens / pullPressureTokens)`, so `pullPressureTokens` pulled tokens weigh as much as one waiting request. `0` leaves the weight at `1/(1+waiting queue)`. See [In-flight pulls](#in-flight-pulls).
- `ttftByDecision` (bool, optional, default: `false`): Records the TTFT of each streaming request whose stream ends naturally in `llm_d_epp_p2p_source_request_ttft_seconds`, labelled with this producer's decision. Adds a response-body hook to the producer.

## Dropping pulled CPU copies

By default a pulled prefix ends up in the CPU tier of both the source and the
puller. With `dropPulledCopies: true`, a request that carries a source also
carries the `kv_hints` action `cpu.invalidate` with `scope: "promotions"`. When
the request finishes, the engine drops the CPU copies that the request fetched
from a secondary tier. Copies stored from the GPU, copies that were already
local, leased copies, and copies another request is reading at that moment stay.

Turn it on when the working set does not fit in the CPU tier of the pool, so
that a second copy evicts other history. Leave it off when the working set fits:
a kept copy then saves a later pull and costs nothing.

Limits:

- The producer needs tier data from the `precise-prefix-cache-producer`. A
  source without tier data gets no action.
- The engine needs the `cpu.invalidate` action with the `promotions` scope, and
  must accept `kv_hints` on its HTTP routes. An engine that does not accept the
  field ignores it and keeps the copy.
- The copy stays until the request finishes, so a long generation frees it late.
- The pool keeps the copy of the source only while the source keeps it. When the
  source evicts it or restarts before the request finishes, no CPU copy is left
  and a later request may have to compute the prefix again.
- The copy can come back. A later request on the same pod that hits the prefix in
  the GPU cache, and loads nothing from CPU or a peer, stores it in CPU again.
- A prefill request that carries `kv_transfer_params.remote_decoder` gets no
  action: its decoder reads the prefill pod's CPU tier, and dropping the copies
  can take blocks from an overlapping prefill on the same pod. The sidecar
  removes the action in the same case, so update the sidecars before you turn the
  option on.

## Cost model

A pull saves the computing pod the prefill of `delta` tokens (the source's cached-token advantage) and costs the transfer of those tokens, a fixed setup cost, and a re-queue delay when the computing pod has a waiting queue: the pulled request is re-admitted through that queue after its blocks arrive. On a loaded pod a recompute also delays every running request's decode steps, while a pull delays only the pulled request; `fleetWeight` credits the pull with that freed prefill. The source is written when

```text
delta * (prefill - transfer) + fleetWeight * running(d) * delta * prefill
  > transferFixed + busy(s) * sourceWait + busy(d) * requeue
```

where `running(d)` is the number of requests running on the computing pod and `busy(x)` is true when pod `x` has at least `busyQueueThreshold` requests waiting. At `fleetWeight: 0` the decision optimizes the pulled request's own latency only.

The cost model also changes how the source is chosen. Instead of sampling within one block of the largest prefix weighted by queue depth, every source is ranked by the wait it adds (`sourceWait` if busy) plus the recompute the computing pod pays for the tokens it holds short of the best-cached source, `(maxCached - cached) * (prefill - transfer)`. Sources within one block's recompute of the minimum are sampled uniformly by request-ID hash. The source is chosen before the computing pod is known, so the ranking prices the shortfall without the `fleetWeight` credit. This does not change the ranking when all sources add the same wait (`sourceWaitMs`, `pullWaitMicrosecondsPerToken`); otherwise it undervalues cache for a loaded computing pod.

Parameters:

- `prefillMicrosecondsPerToken` (float, required): prefill cost per token on the computing pod.
- `transferMicrosecondsPerToken` (float, required): P2P transfer cost per token; must be below the prefill cost.
- `transferFixedMs` (float, optional, default `0`): fixed cost of a pull.
- `sourceWaitMs` (float, optional, default `0`): added when the source is busy. Pulls are served from the source's CPU tier, not its scheduler; a busy source measured no added pull latency on the fleets below.
- `requeueMs` (float, optional, default `0`): added when the computing pod has a waiting queue.
- `fleetWeight` (float, optional, default `0`): credit per running request on the computing pod, in units of the prefill time the pull saves.
- `busyQueueThreshold` (int, optional, default `1`): waiting-queue depth at or above which a pod counts as busy.
- `pullWaitMicrosecondsPerToken` (float, optional, default `0`): requires `trackInFlightPulls`. Adds `ranked pull tokens * pullWaitMicrosecondsPerToken` to a source's rank, the wait the pulls it already serves put ahead of a new one. See [In-flight pulls](#in-flight-pulls).

`prefillMicrosecondsPerToken` and `transferMicrosecondsPerToken` come from an idle pull-versus-recompute ladder (the `calibrate-min-cached-token-delta.sh` recipe in the llm-d guides prints both). `transferFixedMs` and `requeueMs` are larger under load than on an idle pod pair, because the engine re-queues a pulled request after its blocks arrive; measure them on a loaded fleet. Values measured for gpt-oss-120b, TP=1:

| Fleet | prefill | transfer | transferFixed | requeue | sourceWait |
| --- | --- | --- | --- | --- | --- |
| H200, pull over TCP | 33 | 16 | 400 | 400 | 0 |
| B200, pull over RDMA | 19 | 10 | 200 | 125 | 0 |

With `fleetWeight: 1`, a pod with a few requests running pulls any delta above the floor, and an idle pod pulls only deltas whose own prefill saving exceeds the fixed cost (about 23.5K tokens with the H200 values).

The [reusable prefix floor](#reusable-prefix-floor) is published in Produce from the source's cached prefix and `minCachedTokenDelta` alone; the cost model runs in PreRequest, after scheduling. A consumer such as `context-length-aware` can therefore plan prefill work around a pull the cost model declines: with the H200 values and an idle computing pod, every delta below about 23.5K tokens. When a consumer relies on the floor, set `minCachedTokenDelta` near the idle crossover, `transferFixedMs * 1000 / (prefillMicrosecondsPerToken - transferMicrosecondsPerToken)` tokens, so the floor and the decision agree on an idle pod.

```yaml
  - type: p2p-source-producer
    name: p2p-cache-source
    parameters:
      prefixMatchInfoProducerName: precise-cache
      minCachedTokenDelta: 256
      costModel:
        prefillMicrosecondsPerToken: 33
        transferMicrosecondsPerToken: 16
        transferFixedMs: 400
        requeueMs: 400
        fleetWeight: 1
```

## In-flight pulls

With `trackInFlightPulls: true`, a pull counts against its source from the `PreRequest` that writes the source until the request's first response chunk. The computing pod sends its first chunk after it has prefilled, so a streamed request stops counting once its pulled blocks are in use. A non-streaming response arrives as a single chunk, so its pull counts until the response ends. A request that ends without a response chunk (an error or a client disconnect after scheduling) is released at its end of stream. The window also includes the request's queue wait on the computing pod and the rest of its prefill, so the count is an upper bound on the transfers in flight: with no requests waiting on the computing pod the window measured 1.7x to 6.5x the transfer, and with 8 waiting it measured 17.8 s against a 34 ms transfer. `llm_d_epp_p2p_inflight_pull_tokens` sums the sizes of the same pulls, each the tokens its source holds beyond the computing pod. Each EPP replica counts only the pulls it directed. When a source endpoint leaves the pool, its pulls and both series are dropped, and an endpoint that later takes the same name starts at zero; a request still holding a pull from the old endpoint releases it without changing the new count. The producer receives these events from the `endpoint-notification-source`, which is added when the config has none. With `ttftByDecision` also set, the same response hook releases the pull and records the TTFT; each option keeps its own per-request state.

Source selection reads the counts only through `pullPressureTokens` and `costModel.pullWaitMicrosecondsPerToken`, both off by default. Both read a source's ranked pull tokens: the tokens of its pulls whose computing pod had no requests waiting at `PreRequest`. A pull to a pod with requests waiting starts its transfer only when that pod admits the request, which the EPP does not see (the 17.8 s window above), so it is left out. Pulls fanned in at one source slow each other, by more the more tokens they pull, and splitting them across sources recovers the time. The `p2p decision` line logs the chosen source's ranked pull tokens as `sourcePullTokens`, so both weights can be set from data.

## Configuration

Cache-aware scheduling requires confirmed per-tier data, so use a named
`precise-prefix-cache-producer`. Confirmed local-cache accounting excludes
speculative entries when `speculativeIndexing` is enabled. The token producer
must render tokens exactly as the serving model does. This example disables
speculative indexing and shows the producer-side configuration; the consuming
work classifier is documented under [P2P cache-aware prefill work](../../../scheduling/scorer/contextlengthaware/README.md#p2p-cache-aware-prefill-work).

```yaml
plugins:
  - type: token-producer
    parameters:
      modelName: model-name
      vllm:
        url: http://render:8000
  - type: endpoint-notification-source
  - type: precise-prefix-cache-producer
    name: precise-cache
    parameters:
      tokenProcessorConfig:
        blockSizeTokens: 64
      kvEventsConfig:
        topicFilter: "kv@"
        discoverPods: true
        podDiscoveryConfig:
          socketPort: 5557
      speculativeIndexing: false
  - type: p2p-source-producer
    name: p2p-cache-source
    parameters:
      prefixMatchInfoProducerName: precise-cache
      prefillProfileName: prefill
      minCachedTokenDelta: 1
dataLayer:
  sources:
    - pluginRef: endpoint-notification-source
      extractors:
        - pluginRef: precise-cache
```

### Prefill profile name

`prefillProfileName` names the scheduling profile that picks the prefill pod. Unset, it
follows the prefill profile name in the scheduling result, which the profile handler fills
with its configured prefill profile; when the result names none, it is `prefill`. Set it
only to pin a name the result does not carry.

If the resolved name has no profile result with a target, the plugin writes no
`x-llm-d-kv-cache-prefill-p2p-host-port`, and every disaggregated request fails: the
sidecar `offloading` connector returns HTTP 500, and the coordinator `kv-offloading`
connector fails the request before decode is sent.

Behind the routing sidecar, the name comes from the `disagg-profile-handler`:

```yaml
plugins:
  - type: disagg-profile-handler
    parameters:
      profiles:
        prefill: prefill-h200       # the profile that picks the prefill pod
        decode: decode
  - type: p2p-source-producer
    parameters:
      prefillProfileName: prefill-h200   # optional: the result names it too
schedulingProfiles:
  - name: prefill-h200
    plugins: [...]
  - name: decode
    plugins: [...]
```

Behind the coordinator, `header-profile-handler` runs the profile named by
`x-llm-d-epp-profile`, which the coordinator always sets to `prefill` on the prefill
request; with a single configured profile it runs that one whatever its name. That name
lands in the scheduling result, so leaving `prefillProfileName` unset follows it:

```yaml
plugins:
  - type: header-profile-handler
  - type: p2p-source-producer       # prefillProfileName unset: follows the result
schedulingProfiles:
  - name: prefill
    plugins: [...]
  - name: decode
    plugins: [...]
```

## Deployment Requirements

The source results in a transfer only when the serving deployment can
serve and pull the named blocks:

- vLLM includes `OffloadingConnector` with a `p2p` secondary tier, and the routing sidecar runs the `offloading` connector (or `nixlv2` with `--enable-p2p-pull`).
- Every potential source uses `offload_prompt_only: false`. The default `true` omits decode-phase blocks from its offload tier.
- Peers use identical `--block-size` values. vLLM rejects a mismatch with `block_len mismatch`.
- Peers use the same `PYTHONHASHSEED`, so their block hashes agree.
- The precise producer receives KV events from every endpoint that may serve as a source and reports per-tier cache data.

For cache-aware prefill-work routing, follow the
[`context-length-aware` profile and work-range guidance](../../../scheduling/scorer/contextlengthaware/README.md#p2p-cache-aware-prefill-work).

## Metrics

- `llm_d_epp_p2p_source_decisions_total` counts decisions by `endpoint_role` and `outcome`.
  A peer with no advantage reports `no-lead`. A positive advantage smaller than
  `minCachedTokenDelta` reports `below-floor`.
- `llm_d_epp_p2p_source_predicted_pulled_tokens`: prompt tokens the selected source holds beyond
  the computing endpoint, per request sent to pull.
- `llm_d_epp_p2p_source_unpulled_tokens`: the same gap, per request the producer did not send to
  pull, labelled by `outcome` (`declined`, `below-floor`).
- `llm_d_epp_p2p_source_request_ttft_seconds`: TTFT of streaming requests by decision and cost-model
  margin, with `ttftByDecision`.

See [P2P KV-cache source](../../../../../../../docs/metrics.md#p2p-kv-cache-source) for every
outcome, how `endpoint_role` is assigned under a renamed prefill profile, and the vLLM metrics that
report the pulls served.

## Related Documentation

- [Context Length Aware Scorer](../../../scheduling/scorer/contextlengthaware/README.md)
- [Approximate Prefix Cache Producer](../approximateprefix/README.md)
- [Precise Prefix Cache Producer](../preciseprefixcache/README.md)
