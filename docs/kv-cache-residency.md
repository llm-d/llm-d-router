# Precise routing for shared KV caches

**Design proposal** | llm-d-router EPP

## Summary

The Endpoint Picker (EPP) records each cached copy once at the location
that holds it. The precise prefix matcher credits each candidate with the
contiguous prefix its engine can reuse. A pod can reuse KV written by
another pod if it can read the location and load the cached format.

[kvpoold](https://github.com/llm-d/llm-d/issues/3047) and
[LMCache MP](https://github.com/llm-d/llm-d-router/issues/4775) can share the
[precise matcher in #5624](https://github.com/llm-d/llm-d-router/pull/5624).
Each backend supplies chunk residency. Reader bindings identify the
engines that can load those chunks. The matcher combines this information
with each reader's GPU prefix, chunk size and minimum load. Scheduling
plugins consume one result per candidate.

[The alpha integration in #5638](https://github.com/llm-d/llm-d-router/pull/5638)
uses a node-local event stream and one shared backend per scoring profile.
A directory adapter could supply the same information through the
[`TierSource` proposal in #5108](https://github.com/llm-d/llm-d-router/pull/5108).
Both approaches use the location and reader model from
[the placement framework in #5206](https://github.com/llm-d/llm-d-router/pull/5206).
Routing uses observed residency and can operate independently of a placement
policy or executor.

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
of zero when only the second chunk is available. That loses 256 tokens of
reuse for A.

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

A pool can hold a useful chunk even though its publisher is absent from
the candidate list. The matcher includes the pool in the index lookup and
credits only eligible serving endpoints. Both an event stream and a directory
must preserve a suffix when an earlier chunk is missing.

```text
Private engine events     Pool events           Directory (proposed)
         |                     |                        |
   Engine entries        Pool entries            Sparse placements
         |                     |                        |
         +---------------------+------------------------+
                               |
Reader bindings ------> Precise matcher <------ Candidate endpoints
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
with complete chunks, [vLLM OffloadingConnector](https://github.com/vllm-project/vllm/blob/cf0b43a3c2d5a4602d8c89bc8e4fd12e21526a1c/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py#L598-L606)
requires one chunk's worth of additional tokens. [LMCache MP v0.5.9](https://github.com/LMCache/LMCache/blob/v0.5.9/lmcache/integration/vllm/lmcache_mp_connector.py#L1455-L1592)
accepts a positive extension within the engine's servable limit. The
[matcher](https://github.com/llm-d/llm-d-router/pull/5624) expresses these
lengths as `BlocksPerChunk` and `MinLoadBlocks`, rounding the minimum up to a
whole router block. With 16-token blocks, a 256-token chunk requires
16 additional blocks for vLLM offloading. For the tested LMCache MP L1
configuration, `minLoadTokens: 1` rounds up to one block. Disabling
`lmcache.mp.eager_prefetch` lets lookup start from the GPU prefix.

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

The location supplies the tier and reader set. The source reports a chunk
only when all required ranks and groups are readable. A 256-token chunk
spans sixteen 16-token router keys. Matching fifteen keys earns no credit
for that chunk. Preserve smaller GPU hits independently.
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
3. Let `G` be the confirmed GPU prefix and `C` the chunk size in router
   blocks. Start at `floor(G / C) * C`. Require the entire overlapping
   chunk, including the blocks on GPU. Follow consecutive complete chunks
   in the full prompt until the first gap. Let `E` be the exclusive end
   of that run. A speculative hint cannot advance `G`.
4. Test `E - G` against `MinLoadBlocks` **before** limiting credit to
   servable blocks. If the load qualifies, compare `min(E, servable)`
   with the confirmed private prefix. Choose the pool only for a strictly
   longer prefix. Keep the private path on a tie or an insufficient load.
   A pool load cannot resume a later private GPU or CPU run.
5. Count overlapping blocks once. Apply tier weights and `tailOnly` to
   the selected path. A longer confirmed prefix can have a lower weighted
   score when a pool load replaces later GPU hits in the private estimate.
6. Aggregate across prompts after matching each prompt. If a reset or detach
   invalidates the reader bindings during matching, recompute private matches
   for the entire format group. Publish one result per candidate.

For example, A has 256 tokens on GPU and the pool holds `[256, 512)`.
With a 512-token prompt, the matcher can verify all 16 blocks of the second
chunk. The load meets a 16-block minimum. Reserving the final token for
computation leaves 31 complete blocks of credit across both tiers. Applying
the limit first would leave only 15 additional blocks and reject the load.
With a 513-token prompt, the same load earns 32 blocks of total credit.

This follows [#2670](https://github.com/llm-d/llm-d-router/issues/2670).
`kvblock` stores entries, `kvcache` owns matching, and
`precise-prefix-cache-producer` prepares inputs and publishes results. With sharing
disabled, the producer matches only private entries. Scheduling requires no
coordinator or daemon RPC.

### What consumers see

| Output | Meaning |
| --- | --- |
| `MatchBlocks()` | Weighted affinity rounded down to whole blocks |
| `CachedBlockCount()` | Contiguous matched blocks including eligible speculative hints |
| `ConfirmedCachedBlockCount()` | Consecutive reusable blocks supported by residency observations |
| `CachedBlocksByTier()` | Private prefixes measured from zero and, for a selected pool load, its credited end under `node_cpu` |

For A's 513-token prompt with only the second chunk in the pool, the
[producer](https://github.com/llm-d/llm-d-router/blob/8640529986275b93126b6e5eefab86b656f4a9f3/pkg/epp/framework/plugins/requesthandling/dataproducer/preciseprefixcache/producer.go#L801-L817)
reports `gpu: 16` and `node_cpu: 32`. The latter includes the GPU prefix.
The default weights give `16 * 1.0 + 16 * 0.8 = 28.8`, so `MatchBlocks()`
returns 28 and `ConfirmedCachedBlockCount()` returns 32.

[Selective KV](https://github.com/llm-d/llm-d-router/blob/8640529986275b93126b6e5eefab86b656f4a9f3/pkg/epp/framework/plugins/requesthandling/selectivekv/plugin.go#L411-L433)
subtracts the GPU prefix from the largest external tier end, floors the
difference at zero and multiplies by block size. For A it counts
`(32 - 16) * 16 = 256` external tokens. This calculation assumes a single
prompt. The connector must also honor the resulting load decision.

The [P2P source producer](https://github.com/llm-d/llm-d-router/blob/f7dde69d4925c1f4386122c912ac5c6088358822/pkg/epp/framework/plugins/requesthandling/dataproducer/p2psource/producer.go#L715-L738)
uses `cpu` for a prefix available from an endpoint's P2P port. Keeping
`node_cpu` separate prevents a reader from advertising pooled KV to peers.

## Integrating the sources

### Node-local pool events

The [`shared-cpu-events-source` plugin](https://github.com/llm-d/llm-d-router/blob/8640529986275b93126b6e5eefab86b656f4a9f3/pkg/epp/framework/plugins/datalayer/source/kvevents/README.md#shared-cpu-event-publishers)
subscribes once per node at `NodeAddress:socketPort`. The precise producer
references it with `sharedCPUEventsSourceRef`. The engine `kv-events-source`
continues to supply private entries. Each subscription gets a distinct
index owner. Removing the last reader retires that owner, so queued events
cannot grant credit to a later subscription.

The alpha source has the following requirements.

- `podDiscoveryConfig.podLabelSelector` selects engine pods. The deployment
  must verify successful attachment. A label alone cannot detect a failed
  attach. All selected ranks on a node share the same pool.
- Each source configures one model, one full-attention group and a compatible
  layout. Only unsalted text with matching block geometry uses shared hits.
  `chunkSizeTokens` must be a multiple of the router block size.
  `minLoadTokens` defaults to a chunk. `speculativeIndexing` requires a
  minimum of at most one router block.
- The producer requires an in-memory index and a positive `node_cpu` weight.
  A custom backend list replaces the defaults. Redis remains available for
  private indexing.
- One publisher must supply a contiguous sequence per socket. The subscriber
  checks sequence numbers before filtering by model. A gap, repeat, backwards
  sequence, undecodable batch or detected disconnect clears the affected pool.
  A lost final eviction can remain invisible until another batch or disconnect.

### kvpoold

[Prototype #764](https://github.com/llm-d/llm-d-kv-cache/blob/e2ce54c676304af74d0f9bf49b6b134ca58a3622/kvpoold/docs/architecture.md#L49-L62)
publishes readable stores and evictions on one topic. Use one compatibility
namespace per stream until the publisher identifies the namespace on both
events and defines reset scope. Require self-describing events and a known
retrieval unit. Skip unresolved metadata.

The daemon's restart snapshot restores its own records. A new EPP needs a
readable inventory with a publisher generation and sequence number to recover
stores outside the replay buffer. The alpha source accepts live events only
and relearns inventory from fresh stores. [Phase 2 of kvpoold](https://github.com/llm-d/llm-d-kv-cache/blob/ad07723bc2b79506aada72e14f9920cdc5f0fa1c/kvpoold/README.md#limits)
supports engine access to the pool but does not publish its KV events.

### LMCache MP

LMCache MP L1 needs an event adapter to preserve parent hashes, report
upstream loss and distinguish eviction from a relay withdrawing its
observations. Multiple engines can relay the same events. Use the server
identity, incarnation and event sequence to reject late duplicates. See
[the event discussion](https://github.com/llm-d/llm-d-router/pull/5358#issuecomment-8050136207)
and [LMCache #5932](https://github.com/LMCache/LMCache/issues/5932).

For a directory adapter, use the [native chunk hasher and coordinator client
in #5946](https://github.com/llm-d/llm-d-router/pull/5946) to supply sparse
placements to the matcher. Use the server's identity and incarnation for L1.
Shared L2 needs a backend identity, cache namespace and generation independent
of individual server restarts. Credit a range only when every required rank
and object group can read it through that reader's configured tier order.

Choose one authoritative feed per location. If vLLM relays the same L1
events as a directory source, exclude those relayed CPU records from shared
accounting and P2P eligibility. If the feed cannot distinguish private and
shared CPU, keep that combination disabled. A stale directory may still
contain an evicted chunk, so taking the larger of two estimates cannot
reconcile conflicting observations.

### Loss and recovery

Sources with inventory support should handle each failure independently.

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

### CoreWeave results and limits

The H100 trials used Qwen3-0.6B, 16-token GPU blocks and 256-token CPU
chunks. The routing trials called EPP through `ext_proc` and forwarded
the selected request directly to vLLM.

| Routing trial | Router revision | Result |
| --- | --- | --- |
| [kvpoold prototype #764](https://github.com/llm-d/llm-d-kv-cache/pull/764) at `e2ce54c67`, three H100s | `2a49f493f` | All eight forwarded predictions matched vLLM, including a fresh store and an evicted prefix after reconnect. |
| LMCache MP 0.5.9 L1, test adapter, two H100s | `efde22589` | All 12 forwarded predictions matched vLLM. Two additional requests tested the Selective KV threshold after eviction of the first chunk. |

The kvpoold trial also exposed a missed hit. During a gap in reader
membership, a writer stored a 512-token prefix. EPP missed that store
and gave no pool credit after reattachment. A direct request confirmed
the reader could load all 512 tokens.

With a 513-token prompt and only the second L1 chunk present, the policy
allowed 240 external tokens after 272 GPU tokens. With 288 GPU tokens it
predicted 224 external tokens, below the 240-token threshold, and set
`max_load_tokens: 0`. LMCache still loaded all 224 tokens.

A separate one-H100 test sent requests directly to two vLLM processes
sharing a pool. Each case used a fresh 513-token prompt with 256 tokens
on the reader's GPU. The table shows additional tokens loaded with each
`kv_transfer_params` setting.

| Backend | No limit | `max_load_tokens: 0` | `"lmcache.skip_load": true` |
| --- | ---: | ---: | ---: |
| kvpoold [#784](https://github.com/llm-d/llm-d-kv-cache/pull/784) at `ad07723bc`, vLLM `cf0b43a3c` | 256 | 0 | 256 |
| LMCache MP 0.5.9 L1, vLLM 0.35.0, eager prefetch off | 256 | 256 | 0 |

The [LMCache default load policy](https://github.com/LMCache/LMCache/blob/v0.5.9/lmcache/v1/multiprocess/kv_load_policy.py#L86-L102)
uses its own boolean flag. The router's threshold policy sets the vLLM
limit. Verify enforcement separately from the predicted reusable prefix.
These trials exclude Envoy, a production LMCache event adapter, shared L2
and recovery of a warm pool from a subscriber snapshot.

## Alternatives and scope

| Alternative | Tradeoff |
| --- | --- |
| Copy each store to every reader | Reuses endpoint matching, but membership changes require backfill and each reader consumes an index slot. |
| Encode readers solely in [node and pool names](https://github.com/llm-d/llm-d-router/pull/2586) | Convenient for homogeneous deployments. Multiple attachments and compatibility namespaces need explicit bindings. |
| Merge independent tier lengths | Works for nested prefixes. Loses a suffix behind a missing first chunk and cannot describe L1-to-L2 transitions. |
| [Query a directory per request](https://github.com/llm-d/llm-d-router/issues/4817) | Avoids a mirror, adds an RPC to scheduling and still requires composition with GPU hits. |
| Separate producer and TTFT scorer per backend | Allows independent experiments. Other consumers can see different amounts of reusable work. |

Placement, prefetch, pinning and migration belong to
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
4. How should a shared L2 backend signal replacement under the same name
   when its clients stay connected?
