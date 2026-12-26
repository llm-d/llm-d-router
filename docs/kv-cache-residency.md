# Precise routing for shared KV caches

**Design proposal** | 15 December 2026 | llm-d-router EPP

## Summary

In the proposed design, the Endpoint Picker (EPP) records each cached copy
once at the location that holds it. When a request arrives, the precise prefix matcher
credits each candidate with the contiguous prefix its engine can reuse.
A pod that did not write the KV can use it if the pod has access to that
location and can load the cached format.

This gives [kvpoold](https://github.com/llm-d/llm-d/issues/3047) and
[LMCache MP](https://github.com/llm-d/llm-d-router/issues/4775) one routing
implementation. Each integration owns its keys and residency feed. The router
owns reader resolution, prefix matching and the result that scheduling plugins
consume. A deployment can use either backend.

The design adopts the location and reader model from
[the placement framework in #5206](https://github.com/llm-d/llm-d-router/pull/5206).
It extends the `TierSource` contract proposed in [#5108](https://github.com/llm-d/llm-d-router/pull/5108)
to supply readable token ranges per location. The routing work can ship
independently of placement policies and the executor.

## A routing example

A and B share a CPU pool. C runs on the same node but has no attachment to
that pool. A and C each hold the first 256 tokens on GPU. B has an empty GPU
cache. The request has 513 tokens, so the last token still needs computation.
Assume one full-attention group, 16-token GPU blocks and 256-token CPU chunks.

| CPU pool contents | A can reuse | B can reuse | C can reuse |
| --- | --- | --- | --- |
| Both chunks | 256 GPU + 256 CPU | 512 CPU | 256 GPU |
| Only the second chunk | 256 GPU + 256 CPU | 0 | 256 GPU |
| Empty | 256 GPU | 0 | 256 GPU |

With both chunks present, B can take work when A is busy. After the first
chunk is evicted, A can still start its CPU lookup at token 256. B must start
at zero and misses. Measuring each tier from token zero gives a CPU prefix
of zero in both cases where the first chunk is missing. That loses 256 tokens
of reuse for A when the second chunk is available.

### When the GPU prefix ends inside a CPU chunk

Suppose A has 272 tokens on GPU and the request has 769 tokens. Both
connectors start the lookup at token 256. The first 16 tokens of that chunk
are already on GPU, so only the remaining tokens can extend A's prefix.

| Consecutive CPU range (end exclusive) | Additional tokens available | vLLM OffloadingConnector credit | LMCache MP credit |
| --- | ---: | ---: | ---: |
| `[256, 512)` | 240 | 0 | 240 |
| `[256, 768)` | 496 | 496 | 496 |

The minimum applies to the whole run. Rejecting the first 240 tokens before
checking the next chunk would miss a valid 496-token load.

## Design

The [precise producer](https://github.com/llm-d/llm-d-router/blob/f7dde69d4925c1f4386122c912ac5c6088358822/pkg/epp/framework/plugins/requesthandling/dataproducer/preciseprefixcache/producer.go#L620-L649)
filters the index by candidate endpoint ID. A daemon ID fails that filter.
The directory path in #5108 stores placements in the same index but looks up
each tier separately. Both paths need to tell the matcher which parts of the
prompt each candidate can load, before the matcher stops at a missing block.

```text
Engine and pool events                  LMCache directory
          |                                     |
    Canonical request keys               Native chunk keys
          |                                     |
          +--------- KV block index ------------+
                              |
                  Placements for this prompt
                              |
Location readers ------> Precise matcher <------ Candidate endpoints
                              |
                     PrefixCacheMatchInfo
                              |
                 Affinity and load decisions
```

### Locations and readers

A location identifies a cache whose contents can change independently. A
reader is an engine rank that can use that cache through its configured
connector. The pool owns eviction. An engine leaving the pool removes a reader.

| Location | Identity | Eligible readers |
| --- | --- | --- |
| GPU or private CPU | Engine instance, DP rank and tier | Owning rank |
| Secondary CPU tier | Engine instance, rank, tier and secondary owner | Engines supported by that tier |
| Node CPU | Pool instance and compatibility namespace | Compatible clients of that pool |
| Shared storage | Backend instance and cache namespace | Clients configured to read that namespace |

Keep a stable location ID and a generation for the contents it represents.
A replacement at the same address must not inherit stale entries. A reserved
opaque location ID can occupy `PodEntry.PodIdentifier` for shared placements.
The encoding stays inside the index adapter. Only serving endpoints can appear
in a scheduling result.

The data layer resolves membership from pool bindings and topology.
`Topology` or `NodeAddress` identifies possible local pools. A binding must also
establish attachment and compatibility with the request's model revision,
KV layout, hashing configuration and isolation domain. Preserve adapter and
cache-salt identity in matching. If the deployment cannot establish a binding,
omit shared credit for that reader and keep its private matches.

Each reader binding specifies the chunk size and the minimum number of
additional tokens its connector can load. For a single full-attention group
with complete chunks, [vLLM OffloadingConnector](https://github.com/vllm-project/vllm/blob/ac2c98d3fed66b43ecef61fc31af376784c7b15b/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py#L683-L750)
requires one chunk's worth of additional tokens. [LMCache MP v0.5.9](https://github.com/LMCache/LMCache/blob/v0.5.9/lmcache/integration/vllm/lmcache_mp_connector.py#L1455-L1592)
accepts a positive extension within the engine's servable limit. The
[matcher](https://github.com/llm-d/llm-d-router/pull/5624) expresses these
lengths as `BlocksPerChunk` and `MinLoadBlocks`, rounding the minimum up to a
whole router block. In the example, the minimum is 16 blocks for vLLM and
one block for LMCache MP.

The [vLLM event fields](https://github.com/vllm-project/vllm/blob/858bd62adbedf1ce935fd0f4907163f210b67773/vllm/distributed/kv_events.py#L84-L95)
`locality` and `ownership` describe locality relative to the publisher and the
secondary tier that generated an event. Neither establishes reader membership.
Use the configured subscription to identify the publisher. Preserve distinct
owners on store and removal when two tiers on the same engine report `CPU`.

### What a source supplies

An event source can reuse the router's token-to-key mapping. A directory source
can hash the prompt using its native chunk format. Both must be able to
describe a complete retrieval unit relative to one prompt. The following is
an illustrative contract. The matcher may consume the entries during a walk.

```go
type Placement struct {
    LocationID string
    Generation uint64
    StartToken int // inclusive
    EndToken   int // exclusive
}
```

The location supplies the tier and reader set. The source supplies a unit only
when all required ranks and groups are readable. A 256-token chunk represented
by sixteen router keys remains one retrieval unit. A match on fifteen keys
earns no credit for that chunk. Preserve smaller GPU hits independently.
[Issue #2889](https://github.com/llm-d/llm-d-router/issues/2889) and
[PR #2899](https://github.com/llm-d/llm-d-router/pull/2899) cover this boundary.

A source must support lookup beyond a missing earlier chunk when the connector
can skip it. For the directory, compute chained digests from the start of the
prompt once. Query the relevant suffix for each distinct aligned start, or
retrieve sparse placements in a batch. This avoids a lookup per endpoint.
A lookup that stops at the first missing chunk would miss the suffix for A.

For event-backed locations, retain the unit's end key or equivalent retrieval
boundary through indexing and eviction. A missing parent mapping or an
ambiguous chunk boundary yields no shared credit for that unit. For a
directory-backed location, keep the native key namespace separate from
canonical request keys even when both use the same `kvblock.Index`.

### How precise matches a request

1. Group candidates by cache format. Compute keys and the engine's servable
   limit for each prompt. Resolve the location readers among those candidates
   once per group.
2. Include eligible location IDs in the storage filter. Resolve entries to
   candidate identities before eliminating a candidate or ending a chain.
   Apply the same rules to `KeyWalker` and materialized `Lookup`. A directory
   hit can supply the first usable unit even when the engine index is empty.
3. For each endpoint, let `G` be the confirmed GPU prefix length and `C` the
   reader's chunk size in the same units. Start the CPU lookup at
   `floor(G / C) * C`. Require the entire first chunk, including any overlap
   with the GPU prefix. Follow consecutive complete chunks up to the first
   gap or the servable limit. Let `E` be the exclusive end of that run.
   Extend the prefix to `E` only if `E - G` meets the reader's minimum.
   Otherwise keep `G`. Speculative hints cannot advance `G`. For additional
   tiers, follow the connector's supported read order.
4. Count overlapping tokens once. Score the selected units with the configured
   weights and `tailOnly` rules. Preserve independent from-zero tier prefixes.
   Recheck the location generation before publishing. Discard affected shared
   matches if the location changed during the request.
5. Aggregate across prompts only after matching each prompt. Publish once per
   candidate through the configured precise producer instance.

This follows [#2670](https://github.com/llm-d/llm-d-router/issues/2670).
`kvblock` stores entries, `kvcache` owns matching, and
`precise-prefix-cache-producer` prepares inputs and publishes results. Keep
the existing path when shared sources are disabled. No coordinator or daemon
RPC is required during scheduling.

### What consumers see

| Output | Meaning |
| --- | --- |
| `MatchBlocks()` | Weighted affinity for the reusable prefix, with existing rounding |
| `CachedBlockCount()` | Contiguous matched blocks including eligible speculative hints |
| `ConfirmedCachedBlockCount()` | Consecutive reusable blocks supported by residency observations |
| `CachedBlocksByTier()` | Independent prefix from token zero for each tier |

With 256 tokens on A's GPU and only the second chunk in the pool, A has 32
confirmed blocks of 16 tokens each. With weights of 1.0 for GPU and 0.8 for
shared CPU, the weighted sum is 28.8
and the [published match](https://github.com/llm-d/llm-d-router/blob/f7dde69d4925c1f4386122c912ac5c6088358822/pkg/epp/framework/plugins/requesthandling/dataproducer/preciseprefixcache/producer.go#L675-L701)
is 28. The GPU prefix is 16 blocks and the CPU-only prefix is zero. The engine
can load 256 tokens from CPU.

Use `node_cpu` for shared CPU in the first rollout, with a configurable
weight of 0.8. The [P2P source producer](https://github.com/llm-d/llm-d-router/blob/f7dde69d4925c1f4386122c912ac5c6088358822/pkg/epp/framework/plugins/requesthandling/dataproducer/p2psource/producer.go#L715-L738)
interprets `cpu` as a prefix available from an endpoint's P2P port. Reading a
pool grants no permission or capability to serve a peer. A future explicit
transfer capability could replace this naming convention.

Keep the existing affinity and load policies for the first comparison. Verify
the effect of literal counts on in-flight load and prefill/decode selection.
[Selective KV](https://github.com/llm-d/llm-d-router/blob/f7dde69d4925c1f4386122c912ac5c6088358822/pkg/epp/framework/plugins/requesthandling/selectivekv/plugin.go#L411-L433)
derives external reuse from independent tier prefixes. Before enabling that
policy with shared caches, expose the selected external token counts per tier
so it can recognize a CPU suffix. The same counts can support a transfer cost
experiment alongside [#4298](https://github.com/llm-d/llm-d-router/pull/4298).
Charge restore time once.

## Integrating the sources

### kvpoold

Extend [`kv-events-source`](https://github.com/llm-d/llm-d-router/blob/f7dde69d4925c1f4386122c912ac5c6088358822/pkg/epp/framework/plugins/datalayer/source/kvevents/README.md)
with an optional subscription per configured pool on a node. When the daemon
exposes node ports, use `NodeAddress` and the configured ports. Deduplicate
across endpoints and ranks. On removal of the last eligible endpoint, retire
the subscription and invalidate its local observations. A new subscriber
must recover inventory before assuming the pool is empty or warm.

[Prototype #764](https://github.com/llm-d/llm-d-kv-cache/blob/e2ce54c676304af74d0f9bf49b6b134ca58a3622/kvpoold/docs/architecture.md#L49-L62)
publishes readable stores and evictions on one topic. Use one compatibility
namespace per stream until the publisher identifies the namespace on both
events and defines reset scope. Require self-describing events and a known
retrieval unit. Skip unresolved metadata.

The daemon's restart snapshot restores its own records. Its buffered replay
cannot rebuild every warm pool for a new EPP. For full recovery, the daemon
needs to expose a readable inventory with a publisher generation and sequence
cut compatible with the router's snapshot protocol. A live-only trial can
measure coverage while relearning from observed stores.

### LMCache MP

Keep the coordinator mirror, native hashing and rank checks from
[#5108](https://github.com/llm-d/llm-d-router/pull/5108). Replace the
[post-match maximum](https://github.com/llm-d/llm-d-router/blob/9f49c1a4b7df9a732773233e9c759df9532c678a/pkg/epp/framework/plugins/requesthandling/dataproducer/preciseprefixcache/tier_source.go#L115-L145)
with placement input to the common matcher. Use server identity for L1 and
backend plus namespace for shared L2. A deployment with L1 only can also
evaluate [LMCache CPU events](https://github.com/LMCache/LMCache/blob/v0.5.9/docs/design/v1/multiprocess/modules/kv_events.md).
The v0.5.9 event format limits the supported routing profile to uniform,
unsalted, full-attention deployments. [LMCache #5932](https://github.com/LMCache/LMCache/issues/5932)
tracks native identities and recovery.

Choose one authoritative feed per location. If vLLM relays the same L1
events as a directory source, exclude those relayed CPU records from shared
accounting and P2P eligibility. If the feed cannot distinguish private and
shared CPU, keep that combination disabled. A stale directory may still
contain an evicted chunk, so taking the larger of two estimates cannot
reconcile conflicting observations.

### Loss and recovery

| Event | Required behavior |
| --- | --- |
| Engine exits or detaches | Remove its private entries or binding as appropriate. Keep pool data for remaining readers. |
| Pool clears or restarts | Invalidate that generation. Preserve engine GPU and independent L2 entries. |
| Stream gap, decode failure or stale feed | Withdraw affected shared credit. Continue scheduling with other sources. |
| Snapshot races with eviction | Install a complete generation atomically and apply newer ordered changes before exposing it. Reject late updates from retired generations. |
| Directory polling fails | Keep the last complete view only within the freshness limit. Discard partial refreshes. |

A polling source without a consistent snapshot or replay boundary can offer
only bounded-staleness observations. Report that limitation. A routing match
does not pin KV, and the engine remains responsible for handling a miss.

## Rollout and verification

1. **Matcher and reader resolution.** Start with one full-attention group,
   complete CPU chunks and explicitly bound readers. Test GPU prefixes at
   and between chunk boundaries on both index read paths. Keep sharing opt-in.
2. **Source integrations.** Validate kvpoold and LMCache separately against
   the same cases. Compare predicted reuse with engine-reported loads in
   shadow mode before changing a routing decision. Add shared L2 once the
   connector's read order and namespace membership are verified.
3. **Scheduling.** Compare engine-only visibility, shared visibility with
   unchanged scheduling, and shared visibility with calibrated transfer cost.
   Keep the model, cache state, workload and hardware fixed across runs.

Include writer deletion, a detached same-node reader, conflicting owners,
missing ranks, partial chunks, mixed prompts, speculative prefixes, a restart
during a refresh and an endpoint with shared CPU but no P2P service. Test
multiple producer instances on one request. With sharing disabled, compare
outputs and allocations against the existing matcher.

Measure false shared hits and missed reusable tokens by tier, index memory,
EPP latency and allocations, recovery time, throughput and TTFT percentiles.
Use bounded labels for source kind, tier and outcome. Avoid request IDs,
block hashes and location IDs in metric labels.

### Evidence and limits

Local Go probes on [router f7dde69d](https://github.com/llm-d/llm-d-router/commit/f7dde69d4925c1f4386122c912ac5c6088358822)
indexed both synthetic event shapes under a pool ID. With only real endpoints
in the candidate filter, A, B and C received 16, 0 and 16 confirmed blocks in
both nonempty cases. The desired counts are 32, 32 and 16 with both chunks,
and 32, 0 and 16 with only the suffix. Clearing the pool preserved both GPU
prefixes.

Separate probes on [#5108 at 9f49c1a4](https://github.com/llm-d/llm-d-router/blob/9f49c1a4b7df9a732773233e9c759df9532c678a/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/index/shared_store.go#L274-L302)
found the second chunk when querying from token 256 and missed it from zero.
Supplying a full 512-token CPU prefix to the merge raised the confirmed count
from 16 to 32 and left the weighted count at 16.

In a two-H100 test with [kvpoold](https://github.com/llm-d/llm-d-kv-cache/pull/764)
and Qwen3-0.6B, the reader had 272 GPU tokens and the pool held the first
512 tokens of a 513-token prompt. vLLM reported 272 cached tokens and zero
offload bytes loaded. A [local producer replay](https://github.com/llm-d/llm-d-router/pull/5638)
of the captured pool events with the same GPU prefix predicted 272 tokens.
The test used direct engine requests. Live EPP routing and LMCache MP loads
remain unverified.

## Alternatives and scope

| Alternative | Tradeoff |
| --- | --- |
| Copy each store to every reader | Reuses endpoint matching, but membership changes require backfill and each reader consumes an index slot. |
| Encode readers solely in [node and pool names](https://github.com/llm-d/llm-d-router/pull/2586) | Convenient for homogeneous deployments. Multiple attachments and compatibility namespaces need explicit bindings. |
| Merge independent tier lengths | Works for nested prefixes. Loses a suffix behind a missing first chunk and cannot describe L1-to-L2 transitions. |
| [Query a directory per request](https://github.com/llm-d/llm-d-router/issues/4817) | Avoids a mirror, adds an RPC to scheduling and still requires composition with GPU hits. |
| Separate producer and TTFT scorer per backend | Allows independent experiments. Other consumers can see different amounts of reusable work. |

The router does not choose a CPU cache implementation or define a universal
hash format. Placement, prefetch, pinning and migration belong to
[#5206](https://github.com/llm-d/llm-d-router/pull/5206) and
[llm-d #3286](https://github.com/llm-d/llm-d/issues/3286). They can reuse the
location IDs and reader sets without making routing depend on an executor.

## Open questions

1. Which location and reader fields do routing and placement need to share?
   Which details can remain private to the index?
2. How can each backend report complete readable ranges, including a suffix
   after a GPU hit? Which feed is authoritative for each tier?
3. Which engine signal confirms an active pool attachment and its compatibility
   namespace? Should deployments with only static membership run in shadow mode?
4. Should shared CPU reads use a distinct `node_cpu` tier, or should the
   initial implementation expose P2P eligibility as a separate capability?
