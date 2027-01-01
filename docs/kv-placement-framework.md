# KV Placement Policy Framework in EPP

- **Authors:** Kaushik Mitra ([kaushikmitr](https://github.com/kaushikmitr)), Maroon Ayoub ([vMaroon](https://github.com/vMaroon))
- **Status:** Proposed
- **Date:** 2026-12-11
- **Target components:** `llm-d-router` EPP (new `KVPlacementPolicy` and `KVExecutor` plugin types, a location registry in the data layer)

---

## Summary

Agent sessions come back predictably. Yet llm-d acts on KV only when a request arrives. Nothing moves, keeps or drops a session's KV ahead of its next turn.

We propose a framework in EPP for programmable KV placement and lifecycle management. A deployment plugs in its own policies for what KV to move, retain, demote or invalidate, and when. The framework does not prescribe an algorithm, an optimization objective or a workload assumption.

The framework separates two concerns. Both reuse EPP's existing data layer and plugin model.

- **Policy plugins decide what should happen.** They read KV locations and session state from the data layer. They emit intents: retain, demote, invalidate, migrate, cancel.
- **One executor carries out the intents safely.** It enforces budgets, manages each operation's lifecycle and reports outcomes. Queueing, scheduling, retries and concurrency control are its implementation choices.

A policy can be rules in config, run by a built-in rules plugin, or custom Go. A deployment can mix the two, with at most one policy per kind. For example, retention can be rules and placement can be Go.

The framework is accelerator-independent at the policy and intent layers. Engine-specific capabilities are implemented by the executor's location handlers. On TPU the engine already offloads KV through TPU Sync. Support for the KV hint actions there is in progress.

## Context

The mechanisms for acting on KV ahead of a request already exist, under several names.

vLLM accepts KV hints on a request. The hints travel in the KV hint envelope, the `kv_hints` field that holds a list of actions (vLLM #53423). vLLM reads only the envelope. Each action's name starts with a prefix, and the prefix says which tier handles the action (vLLM #69888).

| Tier | Hints it accepts | Status |
| :---- | :---- | :---- |
| vLLM CPU offload tier | `cpu.retain`, `cpu.release`, `cpu.invalidate` | Merged (vLLM #70151, #71189) |
| vLLM storage tiers (file system, object store) | None. The engine moves blocks to and from storage on its own. | |
| A secondary tier behind vLLM | `kv.fetch`, `kv.evict_on_fetch`, `kv.prefetch`, `kv.move`, `kv.no_retain`, `kv.invalidate`. vLLM forwards these untouched (vLLM #53624). | Implemented by at least one secondary tier. vLLM needs no change for them, since it only forwards. |
| vLLM GPU memory | `vllm.set_priority`, `vllm.clear_priority`. The contract also allows CPU and storage. | Open (vLLM #59714). vLLM #38514 implements them for GPU memory, and it is open too. |
| SGLang | No `cpu.*` actions. Only its storage backend for one secondary tier reads hints, and only `kv.fetch`. GPU memory can evict by request priority. That priority is set on the request, not by a hint. | GPU pin and storage prefetch with no request are proposed (SGLang #45189, #54180). |
| Shared node pool (llm-d #3047) | None. The pool is another place blocks can land. | Proposed |

Every tier above that exists today reports its blocks through KV events. So the router can see SGLang's blocks, but it cannot retain or invalidate them with hints today.

- **A CPU-tier lease protects blocks from eviction for a time to live.** It carries no priority. `cpu.retain` grants a lease. `cpu.release` clears the lease and leaves the blocks to normal eviction. `cpu.invalidate` drops the blocks.
- **A secondary tier is a KV store that a deployment adds behind the engine's CPU offload.** vLLM does not act on `kv.*` actions itself.
- **Each `vllm.*` hint names blocks, a priority, a time to live and a tier.**
- **Two names need care.** On a secondary tier, `kv.prefetch` sends blocks to another location. An open vLLM PR (#70499, RFC #72810) uses the same name for loading an engine's own blocks from its CPU tier into its GPU. Retention exists as `cpu.retain` today and as the proposed `vllm.set_priority`.

Hints arrive only on a request today. Both engines have open proposals for hints with no request: vLLM #57103 and SGLang #45189. Nothing on llm-d-router main writes `kv_hints` yet. llm-d-router #4303 is open and would be the first.

Three more things exist or are proposed outside the hints:

- **Blocks move between vLLM engines' CPU tiers, but only on a request.** vLLM's built-in P2P tier pulls blocks from a peer engine's CPU tier into the local one when a request that needs them arrives. In llm-d, the router's `p2p-source-producer` picks that peer and names it on the request.
- **Out-of-band migration between vLLM engines' CPU tiers is proposed.** llm-d-router #2409 copies blocks from one vLLM engine's CPU tier to another's with no request in flight. It builds on that same P2P tier and on the connector control RPC.
- **One KV policy plugin exists.** `selective-kv-policy` (llm-d-router #2833) switches KV loading and offloading for each request. It is one plugin with a fixed set of modes, and it acts only on the request path.

The missing layer is the one that decides when to use those actions. It must say where policies run, what they see, and how their decisions reach a tier safely. Different workloads want different policies, so that layer has to let anyone plug in their own. That layer is this doc.

Modelling locations has a side benefit. Today the router tracks prefixes per pod. It credits a hit in a shared tier only to the pod that wrote it. That applies to a shared store and to a node pool from llm-d #3047. Knowing which engines can read each location fixes that too. llm-d-router #2586 tried node and pool identities for it and was closed unmerged.

The framework is also where the KV ideas from the [Agent Substrate x llm-d co-design](https://docs.google.com/document/d/1LoRJpnDmBof1hgrDYo0T_aYr9jYO7ubMhiL1Ybmd2Mg/edit?resourcekey=0-As34s4cNFZxGDH7UjYQAPg) would run in llm-d. Those ideas are demoting KV during long tool calls, warming it on resume, and copying a parent prefix on forks. This follows that doc's principle that only the router directs KV placement.

This doc draws on two earlier llm-d docs: [KV-Cache Orchestration for Agentic Inference](https://docs.google.com/document/d/1IHMoVuvfroK6-jZbj3uI5dpr1zyAqUh1HcpkAY_CdFY/edit) and [Session-Graph Orchestration for Agentic Inference](https://docs.google.com/document/d/1oet1juFV8oaJC7fswUSMH4L45gFi3Hbux5doEbBzQZo/edit). llm-d-router #1979 tracks that work.

## The framework

![KV placement framework: policies decide, the executor acts on the locations](images/kv-placement-framework.png)

The configured policies share one data layer. The executor is the only part that reaches a KV location. A badly behaved policy can spend its budget, but it cannot hoard memory or flood the network.

Placement and retention actions manage the tiers outside accelerator memory: engine CPU offload, node pools and shared stores. Accelerator memory stays under the engine's control. The router only observes it, through KV events, for routing. Routing treats it as a location (llm-d-router #5358). Placement does not, and the executor has no handler for it. If vLLM #59714 and #38514 land, a handler could also send retention hints for GPU memory.

### KV locations

A KV location is a place where blocks live. Locations are data in EPP's data layer, not a plugin. The two plugin types below, policies and the executor, act on them.

The KV index already tracks blocks per pod and tier from KV events. Locations add two things to it:

1. **A location identity.** A policy can then name a location, as in "retain at engine-7's CPU tier".
2. **Who can read it.** For an engine's own CPU offload that is only the engine. For shared tiers it is every engine on the node or in the pool, taken from topology.

A location carries six things:

```
// KVLocation: one place KV blocks can live. Pseudocode, not an exact type.
KVLocation {
    id          // stable name, e.g. "engine-7/cpu" or "node-a/pool"
    generation  // changes when the contents are replaced, as on a restart or a clear. Entries and intents from an older generation are dropped.
    kind        // engine-cpu, node-pool or store. Selects the executor's handler.
    tier        // medium from KV events (cpu, storage, ...). The scorer weights it.
    owner       // which secondary tier holds the blocks, from KV events. Empty for the engine's own CPU tier.
    readers     // reader bindings: the engine ranks that can load blocks from it directly, with no transfer. Matters once there are shared tiers.
}

// ReaderBinding: how one engine rank reads a location.
ReaderBinding {
    endpoint, rank
    chunkSize   // retrieval unit of the reader's connector
    minLoad     // fewest additional tokens the connector loads
    namespace   // compatibility: model revision, KV layout, hashing config, cache salt
}
```

A reader is not just an engine. Connectors load different amounts from the same chunk, and only engines with a compatible layout can read a location. Routing needs the binding fields to credit a reader correctly (llm-d-router #5358).

Residency means that a location holds a block.

A location does not replace the KV index's `PodEntry`. Nothing like it exists in llm-d today.

- **Each index entry keeps its per-block fields.** Those are `Speculative` and the KV cache group.
- **An entry's pod, tier and owner map to one location.** The pod and tier are `PodIdentifier` and `DeviceTier`. Pod plus tier is not enough. An engine's own CPU tier and a secondary tier on CPU both report `cpu` for one pod, with different owners. The location holds the per-location fields above. Engine-local locations also carry the DP rank. A shared location has no pod: it is identified by its pool or backend plus a compatibility namespace.
- **`id` and `tier` name what the index already has.**
- **`owner` comes from vLLM KV events.** llm-d already decodes it (llm-d-router #3910), but the index drops it today.
- **`generation`, `kind` and `readers` are new.**
- **The tier a location publishes to scoring comes from its kind and medium.** A node pool on CPU publishes `node_cpu`, not `cpu`, because consumers such as `p2p-source-producer` read `cpu` as KV the endpoint can serve to peers. An explicit transfer capability could replace this convention later (llm-d-router #5358).

An index entry finds its location through its pod, tier and owner. A location registry maps each such triple to one location. Removal uses the same key, so one owner's removal does not drop the other's copy. Scoring and policies can then go from a block's entries to their locations and readers. A shared tier's events have no pod. Its entries carry the location's ID in place of a pod, for example `node-a/pool`, and the registry expands that one entry to all its readers. The KV index still records which blocks a location holds. Tier weights stay a scorer parameter.

This proposal owns the location contract: identity, generation, kind, tier, owner and reader bindings. Routing against shared locations is specified in llm-d-router #5358, which matches a request against these locations using each reader's binding. Both use the same location IDs and reader sets. The shared CPU work in llm-d-router #5624 and llm-d-router #5638 is the first concrete case: its pool is a location, and its `SharedCPUReader` is a reader binding.

### KV policies

A KV policy is a plugin that decides what should happen to KV, and when. It reads what the data layer knows: KV locations, prefix matches, session state and load. It runs when a trigger fires. A trigger is an EPP hook or a lifecycle signal. The policy returns intents. It never calls a location itself, which is what makes it safe for anyone to write one.

```go
// KVPlacementPolicy decides what should happen to KV. Illustrative.
type KVPlacementPolicy interface {
    Kind() PolicyKind                                 // retention or placement. At most one of each.
    Triggers() []TriggerType                          // which triggers it runs on
    Decide(ctx context.Context, t Trigger, s Snapshot) []Intent
}

// Intent names an outcome at a location. It says nothing about how to get there.
type Intent struct {
    ID         IntentID     // stable. Used to deduplicate, and as the target of cancel.
    Session    SessionKey   // the verified session the intent is for
    Generation uint64       // the session's actor generation (llm-d #3175), when known
    Action     Action       // retain, demote, invalidate, migrate, cancel
    Blocks     []BlockHash
    Target     LocationID   // where the outcome applies
    Source     LocationID   // for migrate: where to copy from, chosen by the policy
    Lease      *Lease       // for retain: TTL, plus the request's priority
    Revision   uint64       // within one generation, a newer intent supersedes an older one
}
```

#### Intents

Policies express outcomes. The executor chooses the operations.

| Intent | Meaning |
| :---- | :---- |
| `retain` | Keep KV available for a bounded time. It is a lease with a TTL, not a hard pin. The lease carries the request's priority. |
| `demote` | Clear the protection so KV can be evicted under pressure. Nothing is removed. It is not the same as `invalidate`. vLLM calls this action `cpu.release`. |
| `invalidate` | Remove KV from a location |
| `migrate` | Establish residency at another location. The source keeps its copy. |
| `cancel` | Withdraw a pending intent. An operation already running is stopped where the location supports cancellation. |

Each intent becomes a different action on each tier. The executor's handler for the tier does the translation:

| Intent | vLLM CPU offload tier | Secondary tier |
| :---- | :---- | :---- |
| `retain` | `cpu.retain` | None today |
| `demote` | `cpu.release` | `kv.no_retain` |
| `invalidate` | `cpu.invalidate` | `kv.invalidate` |
| `migrate` | None today. Proposed in llm-d-router #2409. | `kv.prefetch` |

`migrate` works across pods and nodes, and between tiers. Examples are staging from a shared store into an engine's CPU tier, and flushing a CPU tier to a store. A `migrate` may carry an initial `retain` at the destination, so prefetched blocks survive until the next turn.

Request-time fetch is not a policy intent. It stays with routing, in the existing `p2p-source-producer`. A request has one `kv_hints` envelope. The producer hands its fetch action to the executor, and the executor builds that one envelope with the fetch and retention actions together. Two writers would overwrite each other.

#### Two kinds of policy

Policies fall into two kinds. Placement only adds residency: it copies blocks to a location and never removes them. Retention only keeps, demotes or removes. The two kinds therefore have distinct responsibilities. Placement adds residency, and retention manages its lifetime. No decision to place or to remove has two owners. A session that resumes elsewhere leaves its old copy behind. That copy loses its protection when its lease lapses, and normal eviction then reclaims it. Retention can also invalidate it.

By default both kinds are rules in config, run by the built-in rules plugin.

| Kind | What it decides | Examples |
| :---- | :---- | :---- |
| Retention rules | What to keep, demote or invalidate, and for how long | By session state. Idle: retain with a TTL. Suspended or ended: `demote`. `invalidate` is an explicit choice when the data must be removed. This can extend to block metadata when producers provide it, such as system prompts retained longer and scratchpads demoted. |
| Placement rules | Where to copy blocks, and whether a copy pays | On resuming: migrate the session's missing blocks to the pod it will run on, if transfer beats recompute within budget. |

Placement rules use named options for the parts that need computation. The rules plugin implements each option. A rule in config only picks one by name:

- **Predicting where a session's next turn will run.** This uses EPP's scoring state.
- **Choosing the source.** `cheapest-source` picks among the locations that hold the blocks and that the destination's handler can copy from. It takes the one in the cheapest tier, using the benchmarked transfer-time parameters. A source does not need the destination among its readers.
- **Comparing transfer time with recompute time.**

Rules contain no expressions. Logic that a named option cannot express belongs in Go. Within this reference rules plugin, more specific rules take precedence, and `invalidate` supersedes `retain` and `demote` when they conflict. These are example policy semantics, not ordering requirements for the whole framework. The rules plugin is one implementation, not a required policy model.

Go is the alternative for either kind. A custom algorithm implements the same plugin type. It suits logic that rules cannot express, including learned predictors. Each kind has at most one policy, rules or Go, so two policies of the same kind never make conflicting decisions.

### KV executor

The executor is the one plugin that turns intents into actions on locations. Exactly one executor plugin is configured for each EPP replica. The operator chooses it. A policy author does not ship one. Across replicas, the executors must be logically consistent on shared KV infrastructure (see Framework contracts).

The executor carries out each intent, within the budgets and only where the target location supports the action. It reports the outcome back to the data layer, so policies can tell whether their decisions paid off. Outcomes come from KV events and from what the location reports. vLLM's CPU tier, for example, counts each hint action as applied, ignored or rejected in its metrics.

Budgets cover bandwidth, retained bytes and concurrent transfers. The operator sets them for each location. They are execution limits, not policy objectives, and policies never see or change them.

The executor keeps engine leases short and renews them in the background while the policy's retain is still in force. If EPP crashes, the renewals stop and the leases lapse. The blocks are then unprotected, and normal eviction reclaims them. Policies never see how the executor acts.

```go
// KVExecutor carries out intents. Illustrative.
type KVExecutor interface {
    // Inline: called in PreRequest. Returns kv_hints for the outgoing request.
    Attach(ctx context.Context, req *Request, intents []Intent) KVHints
    // Background: accepts intents and returns at once. The executor runs them later, off the request path.
    Submit(intents []Intent)
}
```

The executor's config lists the kinds of location it handles. Each kind is a handler inside the executor, behind an internal interface. The interface covers which actions the handler supports, how it encodes an intent as envelope actions, and how it executes, polls and cancels. The table under Intents shows the encoding for two kinds. Adding node pools or stores later means adding a handler, not a new plugin type.

The executor carries out intents in two ways:

* **Inline, on a live request.** This applies when the intent targets the engine a request is already going to. The executor encodes the intent as envelope actions and attaches them to the request as `kv_hints` on the `vllm.Inference` gRPC API. It does this in `PreRequest`, as llm-d-router #4303 does for `kv.fetch`. The executor is the only writer of `kv_hints` on a request. There is no extra network call, and it works with vLLM today.
* **In the background, with no request.** Everything else runs this way: prefetch, renewing an idle session's lease, and demotion driven by a lifecycle signal. `Submit` returns at once, so the executor never adds latency to routing. The executor's background work starts with EPP, like other background data sources. It runs the pending intents within budgets, tracks transfers in flight and processes cancellations. For engines it uses the connector control RPC (vLLM #68331, plus a gRPC `Control` method). For llm-d #3047 node pools it uses the pool daemon, which needs new envelope support.

## Mapping onto EPP

The framework is EPP's existing data layer and plugin model, not a new engine. KV locations and triggers are changes to the data layer and the hooks. KV policies and the executor are new plugin types.

| Part | In EPP | Exists today | New |
| :---- | :---- | :---- | :---- |
| KV location | Data layer: the KV index plus a location registry | The KV index's `PodEntry` (pod plus tier), from engine KV events | A location identity that policies can name, with a generation. Reader bindings for shared tiers. |
| Triggers | EPP hooks, data-layer sources and producers | `PreRequest`, response and endpoint hooks. Prefix match, session state and load producers. | Session lineage (llm-d-router #3912). Harness hints (llm-d-router #4210). The agent lifecycle stream (llm-d #3175). |
| KV policy | A `KVPlacementPolicy` plugin type: Go, or rules in config run by a built-in rules plugin | Nothing | The plugin type and its trigger wiring |
| KV executor | A `KVExecutor` plugin, exactly one for each EPP replica, with a handler per kind of location | Nothing | Inline `kv_hints` in `PreRequest`, and a background path. The engine CPU handler comes first. llm-d #3047 node pools and stores come later. |

## Rollout

The framework lands in three steps. The first is a thin slice through every layer that works with vLLM today.

| Step | What it adds | What it delivers | Depends on |
| :---- | :---- | :---- | :---- |
| 1. Retention on engine CPU, inline | The `KVPlacementPolicy` and `KVExecutor` plugin types. Engine CPU offload as the only kind of location, using the tiers today's index already tracks per pod. Session retention rules. Delivery inline as `kv_hints` on the request. | A session's KV is kept while it is live, and left to normal eviction when it is suspended or ends | Nothing new to build in the engine. `cpu.retain`, `cpu.release` and `cpu.invalidate` are merged in vLLM (#70151, #71189), and `kv_hints` ride on `vllm.Inference` gRPC. `cpu.invalidate` needs a vLLM build newer than the current stable release. |
| 2. Acting with no request in flight | The executor's background path. Lease renewal. `migrate`. Lifecycle triggers. | Idle sessions keep their leases. KV is prefetched ahead of a session's next turn. | The connector control RPC (vLLM #68331, plus a gRPC `Control` method). llm-d-router #2409. Real block hashes (vLLM #71018, merged, and llm-d-router #4329). The llm-d #3175 lifecycle stream. |
| 3. More kinds of location | llm-d #3047 node pools and shared stores, with readers and tier in the data layer | Migration and retention on shared tiers. As a side effect, routing credits a shared-tier hit to every reader. | llm-d #3047 Phase 2, plus KV hint envelope support on its daemon. Residency events or polling from stores. |

Step 1 has no out-of-band path. A hint can only ride on a request, so every retain is attached at `PreRequest`, after EPP picks the pod and before it sends the request. A lease cannot be renewed while a session sits idle. The policy therefore attaches a retain to each request of a session, with a TTL long enough to cover the expected gap. The lease lapses safely if the session does not return.

Readers and tier metadata live in the data layer, not in the executor. Scoring needs them even where nothing acts on a location. Locations, reader bindings and the registry can therefore land with shared-cache routing (llm-d-router #5358) ahead of step 3. Step 3 adds the executor handlers for those locations. Deployments that use approximate prefix producers need a shared store's events or polling for step 3.

## Triggers

Triggers come from EPP hooks and from agents. A harness often knows what comes next before the router does, so agents can send hints. They arrive in two ways:

- **On the request, read by a producer.** They use the Agent Harness Protocol headers proposed in llm-d-router #4210: `x-llm-d-session-id`, `x-llm-d-parent-session-id`, `x-llm-d-session-final` and `x-llm-d-speculative-prefill`. A session key from an actor JWT also works.
- **As an out-of-band stream, read by a background source.** It is keyed by the same session key.

Agent session lifecycle is a concrete background source. It arrives as the out-of-band stream. llm-d #3175 proposes that Agent Substrate publish each session's lifecycle state to llm-d as a signal stream. Each event carries a verified session key, an actor generation, a revision and a state. The session-state producer records each session's lifecycle state and fires a trigger when it changes. That producer exists today for request history (`session-state-producer`). Lifecycle state is new in it. Policies map the triggers to intents:

| Lifecycle state | Intent |
| :---- | :---- |
| `suspended` | Keep the session identity. `demote` the session's blocks. That is `cpu.release` on engine CPU offload and `kv.no_retain` on secondary tiers. Blocks can then be evicted under capacity pressure, and they are not deleted at once. |
| `resuming` | A best-effort, budgeted migrate (`kv.prefetch`) of the session's missing blocks to where it will run. Resume never waits on it. |
| `deleted` or `crashed` (terminal) | `demote` the session's blocks by default. A deployment that must remove the data can choose `invalidate` (`kv.invalidate` or `cpu.invalidate`). On engine CPU this removes blocks only while the session's lease is live. |

If a signal is lost, retain TTLs still expire, so nothing stays protected.

vLLM's `cpu.invalidate` removes blocks by lease. After a `demote` or an expiry there is no lease, so a later `invalidate` removes nothing on engine CPU. Those blocks are already unprotected, and normal eviction reclaims them. Removal within a time bound in that case needs invalidation by block in the engine.

## Framework contracts

Policies and the executor agree on these guarantees. Queueing, scheduling, retries and replica coordination are left to implementations.

1. **Residency is separate from readers.** A shared copy is resident once. It is credited to each engine that can read it, according to that reader's binding: the contiguous run it can load after its GPU prefix, its chunk size and its minimum load (llm-d-router #5358). The credit is weighted by that location's tier.
2. **A migrate is complete only when the destination confirms it.** Confirmation is a KV event or the location's completion report. Acceptance is never reported as completion.
3. **Retention is a lease, and removal is explicit.** `retain` is a TTL that lapses unless renewed. It carries the priority of the request that set it, which EPP already resolves from the request's `InferenceObjective`. The executor uses that priority to choose which leases to renew first when it is over budget. vLLM's CPU tier applies only the TTL today, so ranking inside the engine needs a priority in its lease. vLLM #59714 proposes one, as a `vllm.set_priority` hint. `demote` clears the protection and removes nothing. `invalidate` removes. It does not drop a block that another live lease still holds, so invalidating one session keeps a prefix it shares with another session whose lease is live. A session that is suspended or past its TTL holds no lease, so it can lose a prefix it shares. Clearing a lease, as `cpu.release` does, is not removal. An `invalidate` never interrupts an active read. A retain is a preference, not a hard pin. Under memory pressure the tier can still evict, so no policy can starve engines of memory.
4. **Ordering is the executor's.** The executor decides the order in which pending intents run. Every intent names its session and, where llm-d #3175 provides it, the session's actor generation and revision. The executor rejects an intent from an older generation before it compares revisions. A late `demote` or `invalidate` for a deleted actor then cannot undo a retain for a new actor with the same name. Block hashes cannot stand in for the session, because sessions share prefixes. The executor derives engine lease keys from the session.
5. **A location has a stable identity and a generation, and it reports when its contents are gone.** An engine restart is one case. The location's residency is then cleared, and operations against it are cancelled.
6. **Intents are declarative and safe to repeat.** A policy states an outcome. The executor handles repeated equivalent intents idempotently. A repeated retain may renew its lease, and it creates nothing new. The executor removes duplicate pending operations. A superseded intent cannot override a newer decision.
7. **Executors on shared KV infrastructure stay logically consistent.** Each EPP replica evaluates policies and runs its own executor. Together they must behave as one. An intent takes effect once. A newer revision wins on every replica. Budgets hold for each shared location as a whole. The framework does not require a central executor, and it does not prescribe how executors coordinate. Replica-local state alone is not enough to guarantee this. An implementation must state how it orders decisions for a session across replicas.

## Example config

This is an illustrative EPP config. It is not a schema proposal or a recommended algorithm. Policies and the executor are EPP plugins. For simplicity it configures a single kind of location, each engine's own CPU offload. Budgets are the executor's parameters, enforced per engine.

```yaml
plugins:
  # Retention rules
  - type: kv-retention-rules
    parameters:
      rules:
        - on: { header: x-llm-d-session-id }       # every request of a session (llm-d-router #4210)
          retain: { ttl: 5m }                      # priority comes from the request
        - on: { lifecycle: suspended }             # lifecycle state (llm-d #3175)
          demote: {}                               # clear the lease, blocks stay until evicted
        - on: { header: x-llm-d-session-final }    # sent true on the last turn (llm-d-router #4210)
          demote: {}
        - on: { lifecycle: [deleted, crashed] }    # terminal lifecycle states (llm-d #3175)
          demote: {}

  # Placement rules
  - type: kv-placement-rules
    parameters:
      rules:
        - on: { lifecycle: resuming }    # lifecycle state (llm-d #3175)
          migrate:
            blocks: session-delta        # only blocks missing at the destination
            from: cheapest-source
            to: predicted-target
            retainOnTarget: { ttl: 2m }
            when: transfer-beats-recompute

  # Executor: inline kv_hints and background intents, within budgets
  - type: kv-executor
    parameters:
      locations:                         # kinds of location it handles
        engine-cpu:
          engine: vllm
          budget:                        # enforced per engine
            retainedBytes: 16Gi
            concurrentTransfers: 4
```

The triggers use fields that other proposals already define: the request headers from llm-d-router #4210 and the lifecycle states from llm-d #3175. The header rules work in step 1, since they act on a live request. The lifecycle rules have no request to ride on, so they start in step 2. Block-type matching and the `predicted-target` option follow as producer metadata and scorer-backed prediction mature.

The first two reference policies are one of each kind:

- **Session retention.** Retain while idle, and demote when the session is suspended or ends.
- **Placement.** On a resuming signal, migrate a session's missing blocks to the pod it will run on.

Together they exercise every layer and give a baseline against pull-on-request. Every shipped policy comes with a benchmark. It replays agent traces through `inference-perf`, and the policy ships only if it beats that baseline. Placement pays off when it acts before a turn arrives, which is what the resuming signal allows. A turn that is routed away from its blocks needs no placement rule. Request-time fetch serves it and lands the blocks on the new pod.

## Alternatives considered

- **Request-time actions only.** Examples are today's `p2p-source-producer` and Dynamo's hint policies. Nothing can act while a session is idle or before it resumes.
- **Leave decisions to each tier's local policy.** Examples are KVCR's policy and vLLM's eviction. A local policy cannot see other nodes, routing decisions or session state.
- **One built-in placement policy.** Interactive agents, batch jobs and RL rollouts want different policies. A framework lets each bring its own.
- **Policies calling tiers directly, with no executor.** There would be no shared budgets, deduplication or lease renewal, and one bad policy could flood the network.
- **A shared node pool as the only model.** Per-engine tiers are what vLLM and SGLang ship today. The framework models both.

## Next steps

Proposed sizing, to be confirmed with owners:

- **Short term (2-3 weeks):** step 1. The two plugin types, the engine CPU handler and session retention rules, inline on gRPC. Align with Agent Substrate on lifecycle signals and header naming.
- **Mid term (4-6 weeks):** step 2. The executor's background path and lease renewal, once the connector control RPC has a gRPC method. Then `migrate`, once llm-d-router #2409 and #4329 land.
- **Long term (a quarter):** step 3. llm-d #3047 node-pool and shared-store handlers. Placement policies benchmarked against pull-on-request.

## Non-goals

- A particular placement or eviction algorithm, optimization objective, cost model or prediction model.
- A universal KV block identity or storage format.
- A guarantee that prefetched KV will be reused.
- Accelerator memory on GPU or TPU. Allocation and eviction stay with the engine. Advisory hints are a later extension. One example is demoting KV during a long tool call, then prefetching it back with vLLM #70499.
- Every operation on every kind of location.

## Sources

* llm-d-router #2409: Proactive P2P KV-Cache Migration API
* llm-d #3047: CPU Cache Sharing proposal
* llm-d-router #2586: credit shared KV tiers via node/pool identities
* llm-d-router #3910: preserve session and storage-location fields (`locality`, `ownership`) in vLLM KV events
* llm-d-router #3912: session block paths against KV-event residency
* llm-d-router #4210: Agent Harness Protocol (Agent Context and Agent Hints)
* llm-d #3175: Agent Substrate lifecycle to demote, prefetch and release session KV
* llm-d-router #4303: `p2p-source-producer` writes `kv.fetch` hints on `vllm.Inference` gRPC
* llm-d-router #4207: drop client-supplied `kv_hints` on `vllm.Inference`
* llm-d-router #4329: Send real KV block hashes in `kv.fetch` hints
* vLLM #53421 / #53423: KV hint envelope RFC and implementation
* vLLM #53624: secondary-tier KV hint envelope adapter
* vLLM #69888: CPU offloading tier, best-effort KV hint retention (RFC)
* vLLM #70151 / #71189: CPU-tier retention leases and invalidate
* vLLM #72810 / #70499: `kv.prefetch` from an engine's CPU tier into its GPU (RFC and PR, open)
* vLLM #71018: lossless JSON forms (`payload_json`) for gRPC `Struct` fields, fixing 64-bit `block_hashes` (bug #68216)
* vLLM #68331: generic control RPC channel (`POST /v1/kv_connector/rpc`)
* vLLM #59714 / #38514: `vllm.set_priority` hint contract, and priority-based retention in GPU memory (open)
* vLLM #57103: Programmable KV Cache, with hints that can arrive with no request (RFC, open)
* SGLang #45189 / #57065 / #54180: session-aware KV orchestration, engine control plane, GPU pin and storage prefetch (RFC and PRs, open)
* llm-d guide: tiered prefix cache
* llm-d-router #1979: session-centric prefix-cache affinity and KV-lifecycle orchestration (RFC)
* llm-d-router #2273: cost-aware P2P KV pulls and KV leases
* llm-d-router #2833: `selective-kv-policy` plugin
* [KV-Cache Orchestration for Agentic Inference](https://docs.google.com/document/d/1IHMoVuvfroK6-jZbj3uI5dpr1zyAqUh1HcpkAY_CdFY/edit) (prior art)
* [Session-Graph Orchestration for Agentic Inference](https://docs.google.com/document/d/1oet1juFV8oaJC7fswUSMH4L45gFi3Hbux5doEbBzQZo/edit) (prior art)
