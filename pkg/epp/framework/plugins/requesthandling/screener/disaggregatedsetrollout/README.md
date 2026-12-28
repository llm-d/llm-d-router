# DisaggregatedSet Rollout Screener

**Type:** `disaggregatedset-rollout-screener`
**Interfaces:** `requesthandling.Screener`, `requesthandling.ResponseHeaderProcessor`

This plugin prevents incompatible prefill and decode Pods from serving the same
request during a `DisaggregatedSet` rollout. It runs before every scheduling
profile, so the compatibility constraint cannot be undone by a later filter,
scorer, or picker.

## Why Revision Screening Is Needed

A `DisaggregatedSet` revision represents one complete version of the whole
disaggregated deployment, including every role. If the configuration of any
role changes, the controller creates a new revision for the entire
`DisaggregatedSet`. All prefill and decode Pods created for that version receive
the same `disaggregatedset.x-k8s.io/revision` label, while Pods from the previous
version retain their old revision label.

The router uses this label as a compatibility boundary: a prefill Pod and a
decode Pod may serve the same request only when their revision labels are
equal. For example, it may pair a prefill Pod labeled `rev-A` with a decode Pod
labeled `rev-A`, but never a prefill Pod labeled `rev-A` with a decode Pod
labeled `rev-B`.

Pairing Pods from different revisions can be troublesome:

- The revisions can use incompatible KV-cache formats.
- Switching libraries or inference-engine versions can change the KV-cache
  transfer protocol without backward compatibility.
- An unreliable old revision can produce corrupted KV-cache state that should
  not reach the new revision.
- A rollout can move Pods to a different driver through a `nodeSelector` or
  toleration. Old and new drivers can be incompatible with the KV-cache
  transfer mechanism.

Rolling out all roles at exactly the same percentage is not always possible.
Replica counts are integers, and each role is constrained by its own surge and
unavailable limits. For example, consider a deployment whose stable shape is
2 prefill Pods and 10 decode Pods. An intermediate state can be:

```text
                 prefill   decode
old revision A      2         9
new revision B      1         1
```

Selecting a revision from the prefill pool alone would send about 67% of
requests to A and 33% to B. However, B has only 1 of the 10 decode Pods and can
represent only about 10% of decode capacity. That can overload B's decode side
while leaving A's decode capacity unused.

The
[DisaggregatedSet rollout KEP](https://github.com/kubernetes-sigs/lws/tree/main/keps/766-DisaggregatedSet)
explains how the controller keeps role progress as close as integer replica
counts permit. To inspect a concrete rollout, run the planner from the root of a
[`kubernetes-sigs/lws`](https://github.com/kubernetes-sigs/lws) checkout. This
example uses a 2P:10D deployment with `maxUnavailable: 2` for both roles:

```bash
cd "$(go env GOPATH)/src/github.com/kubernetes-sigs/lws"
go run ./hack/plan-steps \
  --source '{"prefill": 2, "decode": 10}' \
  --target '{"prefill": 2, "decode": 10}' \
  --surge '{"prefill": 0, "decode": 0}' \
  --unavailable '{"prefill": 2, "decode": 2}'
```

```text
Roles: [decode prefill]
Source: decode=10, prefill=2
Target: decode=10, prefill=2
Config: decode(surge=0, unavailable=2), prefill(surge=0, unavailable=2)

Step  Old decode  Old prefill  New decode  New prefill  Total  Action
----  ----------  -----------  ----------  -----------  -----  -----------------------------
0     10          2            0           0            12     initial
1     8           2            0           0            10     old decode -2
2     8           2            2           0            12     new decode +2
3     6           1            2           0            9      old decode -2, old prefill -1
4     6           1            4           1            12     new decode +2, new prefill +1
5     4           1            4           1            10     old decode -2
6     4           1            6           1            12     new decode +2
7     2           1            6           1            10     old decode -2
8     2           1            8           1            12     new decode +2
9     0           0            8           1            9      old decode -2, old prefill -1
10    0           0            10          2            12     new decode +2, new prefill +1
```

At steps 2 and 3, the new revision has no prefill Pod, so it cannot serve a
request. Once both revisions are covered, decode is the globally largest role.
`max-role` therefore produces these old/new revision shares:

- Step 4: 60% old, 40% new.
- Step 6: 40% old, 60% new.
- Step 8: 20% old, 80% new.

## Request Lifecycle

For every Pod notification, the plugin tracks each labeled Pod's revision, role,
and readiness. Only Ready Pods contribute to the traffic distribution. A
NotReady Pod from a second revision enables revision-decision coordination
before that revision can receive traffic. For a request without a strict
revision header, the plugin then:

1. Removes every revision that has no Ready Pod for any required role, because
   a revision missing one role cannot serve the request.
2. Computes a weight for each remaining revision.
3. Chooses one candidate revision using those weights. The draw is random, or
   keyed on the request when [revision affinity](#revision-affinity) is
   enabled.
4. When Pods from multiple revisions are observed and `disableCoordination` is
   false, atomically stores or reads the revision decision through the
   configured `CrossReplicaSyncer`, keyed by `x-llm-d-revision-decision-id` or
   its `x-request-id` fallback. Without a syncer, it stores the decision in the
   local EPP process. A single observed revision requires no coordination.
5. Exposes only the resulting revision's endpoints to all scheduling profiles.
6. Stamps the selected endpoint's revision into the configured response header.

```text
Ready Pod counts
       |
       v
remove incomplete revisions -> choose one covered revision
       |                               |
       +-------------------------------+
                                       v
                        filters, scorers, and picker
                                       |
                                       v
                         stamp the selected revision
```

When a strict revision header is already present, the plugin does not make a
new weighted choice. It keeps only endpoints with that revision. The header
revision is not checked against this EPP's own distribution: in P/D the prefill
EPP that chose it already checked its coverage, and the decode EPP's Pod watch
can lag behind, for example while the revision's first prefill Pod turns Ready.
The Director removes the configured revision header unless the Coordinator
authenticates the forwarded value or the EPP uses `trustCaller` on an isolated
ingress. Passthrough requests marked as unsanitized still lose the header.

Coordination is enabled by default and does not add a syncer round trip during
normal operation. The plugin calls `GetOrSet` only while it observes Pods from
multiple revisions, including NotReady Pods for a revision that is starting.
With one observed revision, every request has the same possible revision and
the plugin uses it directly. A same-host Redis `GetOrSet` benchmark measured
~0.2 ms P50 at 1,000 requests per second, so the rollout-only overhead is
typically negligible compared with model-serving latency. Network topology,
authentication, and TLS can change this measurement.

### Separate Prefill and Decode EPPs (P/D)

Prefill first chooses a covered revision and stamps it into the
`x-llm-d-disagg-revision` response header. The coordinator forwards that default
header into the decode request. If `revisionHeaderName` is customized, add the
custom name to the coordinator's `forward_response_headers`. Decode treats the
header as a strict constraint and never calls `GetOrSet`, so the prefill and
decode EPPs do not need to share a `CrossReplicaSyncer`:

```text
prefill request -> choose revision B -> x-llm-d-disagg-revision: B
                                             |
                                             v
decode request  -> strict revision B -> no GetOrSet
```

A decode request without the forwarded `x-llm-d-disagg-revision` does not implement
the supported P/D protocol. Do not rely on `GetOrSet` to coordinate separate
prefill and decode EPPs.

On shared ingress, configure Coordinator signing and EPP
`requestHandler.trustedCallerAuth` with the same secret. Without an EPP
verifier, the Director drops the configured revision header under `strip` and
`reject`, even if the Coordinator signed it. Use
`requestHandler.bodyFieldsSanitizationPolicy: trustCaller` only on isolated
ingress that external clients cannot reach. Unsanitized passthrough requests
still lose the revision header.

- **Coordinator first.** Revision pinning continues during the upgrade. An
  older EPP can forward the new routing proof header to a worker when the
  downstream path leaves that header intact.
- **EPP first.** An upgraded EPP on shared ingress drops the revision pin from
  an older Coordinator until that Coordinator starts sending valid proofs.
  Prefill and decode can then select different revisions during the upgrade.
- **Rollback.** Roll back the EPPs that receive Coordinator phase requests
  before rolling back the Coordinator. This keeps an upgraded EPP from
  receiving phase requests from a Coordinator that sends no proof. The same
  worker-header exposure applies while an older EPP receives proofs.

An unsigned gRPC phase still hashes the wire body when attaching a routing
proof. See [Rollout revision proofs](../../../../../../../docs/coordinator_architecture.md#rollout-revision-proofs).

For this sequential P/D protocol, coordination can be disabled. Each
logical request makes one unpinned revision choice in prefill, and the forwarded
header pins decode to that choice:

```yaml
revisionGating:
  disableCoordination: true
```

Disabling coordination is an optional optimization. Use it only when the
deployment cannot issue parallel E/P/D requests. When the serving topology is
uncertain, leave `disableCoordination` unset.

When every request reaching the decode EPP carries the forwarded header, the
decode EPP makes no revision choice, so it can run the Screener in
[`disabled`](#disabled) mode:

```yaml
- type: disaggregatedset-rollout-screener
  parameters:
    revisionGating:
      mode: disabled
```

This mode watches no Pods and does not use `scope`, `requiredRoles`, or
`affinity`, and it rejects `overflow`, so the decode EPP needs none of the
plugins those settings reference, such as a prefill prefix-cache producer or a
prefill concurrency guard. Leave `affinity` unset: its `sources` still declare
request attribute dependencies in this mode. Strict filtering on the header and
response stamping still apply.

A decode EPP that also receives requests without the header, such as the
coordinator's `conditional-decode` phase, which runs before prefill, chooses the
revision for those requests and needs an active mode with the same
`requiredRoles` as prefill. Its `scope` must then match the Pods of every
required role, not only the decode pool.

With revision gating active and neither `disableCoordination` nor
`localCoordination` set, EPP fails at startup when the configured
`CrossReplicaSyncer` does not support `GetOrSet`, such as `p2p-syncer`.

### Parallel Encode Requests (E/P/D)

Parallel encode requests cannot wait for an earlier response to provide
`x-llm-d-disagg-revision`. The coordinator gives them the same
`x-llm-d-revision-decision-id`, and atomic `GetOrSet` makes the first proposed
covered revision authoritative for that logical request. This prevents
parallel encode requests reaching different EPP replicas from selecting
different rollout revisions. E/P/D configurations must keep
`disableCoordination: false` and must share a `CrossReplicaSyncer` across EPP
replicas. A single EPP process can use the local fallback. As soon as a phase
response supplies `x-llm-d-disagg-revision`, the coordinator forwards that
header to later requests, which use strict filtering instead of `GetOrSet`.

When every request of a logical request reaches one EPP process, such as when
EPP runs in the same process as the Coordinator, set `localCoordination` to keep
revision decisions in that process while a `CrossReplicaSyncer` such as
`p2p-syncer` shares other state across replicas:

```yaml
revisionGating:
  localCoordination: true
```

`localCoordination` is not correct for EPP behind Envoy or another gateway with
several EPP replicas. Parallel encode requests of one logical request can reach
different replicas there, and each replica then makes its own decision, so
those requests can select different rollout revisions.

### One EPP

The Screener runs once before the disaggregated scheduling profiles. Choosing
one revision up front gives the decode and prefill profiles the same restricted
candidate set, so they cannot independently select different revisions.

## Revision Gating Modes

### `max-role`

The plugin first totals each required role across all covered revisions and
selects the globally largest role. It then weights every revision using that
same role:

```text
dominantRole = argmax(role) sum(Ready Pods for role across covered revisions)
weight(revision) = Ready Pods for dominantRole in revision
```

For the 2P:10D example:

```text
global totals: prefill = 3, decode = 10
dominant role: decode
A: 9 decode Pods
B: 1 decode Pod
traffic: A 90%, B 10%
```

The dominant role is selected once for the whole distribution. It cannot be
prefill for one revision and decode for another. If role totals are equal, the
first role in `revisionGating.requiredRoles` wins the tie.

This mode is useful for a stable, intentionally asymmetric role ratio such as
2P:10D or 10P:2D. It assumes that the more numerous role is a reasonable proxy
for the deployment's traffic-limiting capacity. It is less reliable when the
deployment changes between prefill-heavy and decode-heavy shapes or when the
role ratios differ substantially between revisions.

Set `revisionGating.shareRole` to name the weighting role instead of taking
the largest one. Coverage still requires a Ready Pod in every role of
`requiredRoles`:

```yaml
revisionGating:
  mode: max-role
  requiredRoles: [prefill, decode]
  shareRole: prefill
```

```text
A: 5 prefill, 7 decode
B: 1 prefill, 2 decode
without shareRole: decode is dominant, traffic: A 77.8%, B 22.2%
shareRole prefill: traffic: A 83.3%, B 16.7%
```

With `shareRole: prefill`, B's share is its fraction of Ready prefill Pods.
It does not change when a revision adds or removes decode Pods, as long as
each revision keeps at least one Ready decode Pod. A revision with none has
share 0.

### `sum`

The weight of a revision is the total number of Ready Pods across the required
roles:

```text
weight(revision) = sum(Ready Pods for every required role)
```

For the 2P:10D example:

```text
A: 2 + 9 = 11
B: 1 + 1 = 2
traffic: A 84.6%, B 15.4%
```

`sum` uses progress from every role and is a more general heuristic when role
ratios can change because of scaling, readiness changes, or a topology change.
When every revision has the same P:D ratio, `sum` and `max-role` produce the
same traffic percentages.

Neither mode is an exact capacity model. Exact weighting would require the
relative request capacity of a prefill Pod and a decode Pod, not only their
counts.

### `disabled`

This mode disables revision coverage checks and weighted revision selection.
Strict revision selection and response-header stamping remain enabled:

- With no revision header, all located candidates continue to filters,
  scorers, and the picker.
- The selected endpoint's revision is still stamped on the response.
- With a revision header, only matching endpoints remain. No match fails
  closed.

This mode does not make a revision decision. It cannot keep separate EPPs, or
the profiles of a single EPP, on one revision.

## Revision Header

The revision header is always strict. When a request supplies it, the Screener
keeps only endpoints whose revision label has the requested value, in every
gating mode. The required-role coverage check applies only to a revision the
Screener chooses itself. No match fails closed.

The Screener stamps the selected endpoint's revision into the same response
header. Other label affinities, such as slice affinity, belong in a
[`header-label-affinity-scorer`](../../../scheduling/scorer/headerlabelaffinity/README.md).

## Configuration

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: disaggregatedset-rollout-screener
  name: rollout-screener
  parameters:
    scope:
      labelSelector: "disaggregatedset.x-k8s.io/name=my-set"
    revisionGating:
      revisionHeaderName: x-llm-d-disagg-revision
      revisionLabelKey: disaggregatedset.x-k8s.io/revision
      roleLabelKey: disaggregatedset.x-k8s.io/role
      mode: max-role
      requiredRoles: [prefill, decode]
- type: header-label-affinity-scorer
  name: slice-affinity
  parameters:
    headerName: x-disagg-slice
    labelKey: disaggregatedset.x-k8s.io/slice
- type: weighted-random-picker
  name: picker

schedulingProfiles:
- name: decode
  plugins:
  - pluginRef: slice-affinity
    weight: 3
  - pluginRef: picker
```

The Screener is discovered from the top-level `plugins` list and runs once per
request. Do not add it to a scheduling profile.

## Parameters

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `scope.labelSelector` | string | Yes for `sum` and `max-role` | | Selects the Pods observed for cross-role revision coverage. Must match the Pods of every role in `requiredRoles`; when a required role has no Ready Pod in scope in any revision, or no Pod in scope carries both `roleLabelKey` and `revisionLabelKey`, the Screener logs `Required roles have no Ready Pod in scope` with the missing roles. |
| `revisionGating` | object | Yes | | Revision screening configuration. |
| `revisionGating.mode` | string | Yes | | `sum`, `max-role`, or `disabled`. |
| `revisionGating.requiredRoles` | array | Yes for `sum` and `max-role` | | Roles that must each have a Ready Pod for a revision to receive traffic. List order breaks a `max-role` tie. |
| `revisionGating.shareRole` | string | No | | With `max-role`, the role in `requiredRoles` whose Ready Pod counts weight every revision. Omit to weight by the role with the most Ready Pods across covered revisions. |
| `revisionGating.revisionHeaderName` | string | No | `x-llm-d-disagg-revision` | Request and response header carrying the rollout revision. A supplied value is a strict constraint. |
| `revisionGating.revisionLabelKey` | string | No | `disaggregatedset.x-k8s.io/revision` | Label identifying a rollout revision. |
| `revisionGating.roleLabelKey` | string | No | `disaggregatedset.x-k8s.io/role` | Label identifying a Pod role. |
| `revisionGating.disableCoordination` | boolean | No | `false` | Disables coordination of rollout revisions across parallel requests. Set only for known sequential P/D deployments; E/P/D requires coordination. |
| `revisionGating.localCoordination` | boolean | No | `false` | Stores revision decisions in the local process instead of the `CrossReplicaSyncer`, so a syncer without `GetOrSet` passes startup. Set only when every request of a logical request reaches one process; see [Parallel Encode Requests (E/P/D)](#parallel-encode-requests-epd). Cannot be combined with `disableCoordination`. |
| `revisionGating.overflow.guardPluginName` | string | No | | Enables overflow: when this filter admits no endpoint of `overflow.role` in the drawn revision, the request goes to a revision where it admits one; see [Revision Overflow](#revision-overflow). A fail-closed scheduling filter. |
| `revisionGating.overflow.role` | string | No | `prefill` | The role whose endpoints must have room; one of `requiredRoles`. |
| `revisionGating.affinity.mode` | string | No | `none` | `none` draws each request's revision at random. `prefix` keys weighted rendezvous selection on a session identifier from `affinity.sources` or the text conversation prefix; see [Revision Affinity](#revision-affinity). |
| `revisionGating.affinity.sources` | array | No | | With `prefix`, sources that resolve a session identifier in priority order, ahead of the conversation prefix. Each entry sets exactly one of `header` (a request header) or `attribute` (a request attribute such as `agent-identity`), with an optional `producer`. |
| `revisionGating.affinity.prefixCache` | object | No | | With `prefix`, selects the revision holding the longest cached prefix for requests with no session identifier or conversation prefix, such as pre-tokenized requests; see [Prefix Cache Affinity](#prefix-cache-affinity). Requires `sum` or `max-role`. |
| `revisionGating.affinity.prefixCache.producerName` | string | No | | Name of the `PrefixCacheMatchInfo` producer, as in `prefix-cache-scorer`. Empty selects the default producer. |
| `revisionGating.affinity.prefixCache.minLeadBlocks` | integer | No | `2` | Matched blocks the best revision must hold beyond every other covered revision. |
| `revisionGating.affinity.prefixCache.shareSlack` | number | No | `0.1` | How far, from `0` to `1`, a revision's recent fraction of selections may run above its share before the cache step stops choosing it. |
| `revisionGating.affinity.sticky` | object | No | | With `prefix`, keeps each keyed session on its first assigned revision while that revision stays covered; see [Sticky Assignment](#sticky-assignment). Requires `sum` or `max-role`. |
| `revisionGating.affinity.sticky.idleTTL` | duration | No | `30m` | How long an assignment stays after the last request of its session, from `10s` up to `24h`. A use reaches peers only with the table's next refresh, once a second, and a `p2p-syncer` peer keeps a value 3s after its last refresh by default, so a shorter TTL could expire a busy session on a peer. |
| `revisionGating.affinity.sticky.maxSessions` | integer | No | `16384` | Assignments one EPP replica holds, up to `32768`. A new session beyond it is served by rendezvous and not stored. |
| `revisionGating.affinity.sticky.timeout` | duration | No | `50ms` | Bound on the syncer calls that arbitrate a first assignment and any replacement of it, together, up to `1s`. |
| `revisionGating.trafficSplit.labelKey` | string | No | `disaggregatedset.x-k8s.io/name` | Pod label whose value names a revision's class; by default each DisaggregatedSet is a class. |
| `revisionGating.trafficSplit.percent` | map | No | | Percent of traffic per class, each within [0, 100], sum at most 100; see [Canary Testing](#canary-testing-traffic-split). |
| `revisionGating.trafficSplit.takeOver` | boolean | No | `false` | When no unlisted revision is covered and the listed percents sum below 100, let the listed classes serve all traffic. Off: such requests get `503`. |
| `revisionGating.trafficSplit.routes` | array | No | | Requests to send to a class; see [Canary Testing](#canary-testing-traffic-split). |
| `revisionGating.trafficSplit.routes[].to` | string | With the default `labelKey` | | Class to route to, such as a DisaggregatedSet name. |
| `revisionGating.trafficSplit.routes[].header` | string | No | `x-llm-d-inference-fairness-id` | Request header to match. |
| `revisionGating.trafficSplit.routes[].values` | array | Yes | | Header values that match. |

## Revision Overflow

Flow control admits on the average load of the whole pool, so during a rollout
one revision can be full while the other has room. A fail-closed concurrency
filter then rejects the request with HTTP 429 although capacity exists.

```yaml
    - type: concurrency-detector
      name: prefill-concurrency-guard
      parameters:
        maxConcurrency: 8
        headroom: 0.5
        failOpen: false
    - type: disaggregatedset-rollout-screener
      parameters:
        revisionGating:
          mode: max-role
          requiredRoles: [prefill, decode]
          overflow:
            guardPluginName: prefill-concurrency-guard
```

- Use the same guard plugin as the prefill profile's filter, so the Screener
  and the profile decide room alike.
- After drawing a revision, the Screener runs the guard on the endpoints of
  `overflow.role` in the drawn revision. When it admits none, the request goes
  to a revision where it admits one, drawn over those revisions' shares. The
  limits stay in the guard's config, so the two cannot drift apart. Only
  endpoints in `scope` count as room.
- The guard must fail closed: a filter that returns every endpoint when all
  are full never shows a full revision. A `utilization-detector`, or a
  `concurrency-detector` with `failOpen` unset or `true`, is rejected at
  startup.
- Nothing is stored: the next request is drawn again as usual, so only the
  overflowed request leaves the drawn revision.
- When no revision has room, the drawn revision is kept. A strict revision
  header is never overridden.
- The guard runs before the data producers, so a token limit sees the
  endpoint's in-flight tokens but not the uncached tokens of this request. A
  full endpoint of another role (for example decode) does not trigger
  overflow.
- The Screener runs before the P/D decider, so it checks prefill room even for
  a request the decider will later serve decode-only; with an always-disaggregate
  decider every request uses prefill. It also sees the endpoints before other
  Screeners narrow them.
- Coordination wins over overflow. When a request is screened again under a
  decision ID that already holds a revision (the phases of one P/D or E/P/D
  request, or a proxy retry that keeps `x-request-id`), it gets that revision
  even if it is full, so every part of the request stays on one revision.
- `llm_d_epp_disaggregatedset_revision_overflow_total`
  counts overflows by source and target revision, once per decision.

## Canary Testing (Traffic Split)

A canary works without any configuration: a second DisaggregatedSet in the
Screener's scope gets a share by its Ready Pod counts (for example 1 of 10 Pods,
about 10%). `trafficSplit` adds control:

- Send chosen tenants to the canary.
- Give the canary a fixed percent of traffic, whatever its size.

Either way, sessions keep their version, so their KV cache stays warm.

```yaml
revisionGating:
  trafficSplit:
    routes:
    - to: glm53-canary                         # canary DisaggregatedSet
      header: x-llm-d-inference-fairness-id    # default
      values: [team-a, team-b]                 # these tenants go to the canary
    percent:
      glm53-canary: 5                          # optional: 5% of everyone else
```

- A class is the value of `labelKey` on a revision's Pods; by default
  `disaggregatedset.x-k8s.io/name`, so each DisaggregatedSet is a class.
- `routes`: a request whose `header` value is in `values` goes to `to`; the first
  match wins. If `to` has no covered revision, the request follows `percent`.
- `percent`: a fixed share for a class; the rest split by Ready Pod counts. A class
  with no covered revision gives its share back. Overflow and the prefix-cache step
  never raise a class above its percent.
- A class that only routes target, or set to `0`, gets no other traffic.
- If no other revision is covered, unrouted requests get `503`, unless
  `takeOver: true` or the running listed classes' percents add up to 100 (such
  as `{canary: 100}`).
- An empty `trafficSplit` changes nothing.
- A caller-supplied revision header is honored only from a trusted caller; see
  [Rollout revision proofs](../../../../../../../docs/coordinator_architecture.md#rollout-revision-proofs).
- The revision proof covers only the revision header, not `routes[].header`: set
  or strip that header (and the deprecated `x-gateway-inference-fairness-id`) at
  the gateway, or a caller can pick its route.

### Live changes

With `--watch-config-file`, an edit to `trafficSplit` alone applies without a
restart. Any other edit to this plugin is refused and the running config stays.

To remove a canary, set its percent to `0` and drop its routes, wait for every
EPP replica to reload, then scale it to zero. Scaling it down while it still
takes traffic can fail an in-flight request.

## Revision Affinity

With the default random draw, consecutive turns of one session land on the old
and new revisions roughly in proportion to their shares. Each switch lands on a
revision that does not hold the session's KV cache, so the prefix is
recomputed, and under load the revisions keep evicting each other's working
sets for the whole rollout.

`affinity.mode: prefix` selects revisions with weighted rendezvous hashing
(`-ln(u) / share` per covered revision, lowest score wins):

```yaml
    revisionGating:
      mode: max-role
      requiredRoles: [prefill, decode]
      affinity:
        mode: prefix
        sources:                      # optional
        - header: x-session-id
        - attribute: agent-identity
```

- Key order is the first non-empty session identifier from `sources`, in
  order, then the text conversation up to and including its first user message
  (plus `cache_salt`) for OpenAI chat completions, Anthropic messages, and
  OpenAI Responses. A Responses string `instructions` precedes the input, and a
  string `input` counts as one user message. An `attribute: agent-identity`
  source reads the identifier resolved by the
  [`agent-identity`](../../requestheader/agentidentity/README.md) plugin, which
  keeps an agent session on one revision across context compaction. Later turns
  repeat that prefix or session identifier, so turns of a session select one
  revision while sessions sharing only a system prompt still spread out.
- Requests with nothing to key on fall back to the weighted random draw:
  completions, Responses requests that set `previous_response_id` or
  `conversation`, bodies without a user message, and prefixes containing tool
  calls or non-text blocks (such as images, audio, video, or E/P/D encode
  priming requests without a session identifier).
- Pre-tokenized requests are keyed only by a session identifier from
  `sources`. Token IDs carry no turn boundary, so the conversation prefix never
  applies to them: vLLM `/inference/v1/generate`, SGLang `/generate`, tokenized
  vLLM gRPC Generate and Embed, and completions or embeddings with token-ID
  input fall back to the weighted random draw unless a source resolves.
  Configure `sources` (for example a session header) or
  [`prefixCache`](#prefix-cache-affinity) when tokenized traffic needs revision
  affinity. vLLM gRPC Generate with text input is a completions
  request and behaves the same way. Vertex AI gRPC chat completions and
  Responses requests use the conversation prefix like their HTTP forms.
- Shares hold in aggregate across keys for any number of revisions. Changing
  one revision's share or coverage moves keys only to or from that revision;
  sessions on the remaining covered revisions stay put regardless of revision
  names.
- Strict revision headers, revision overflow, and coordination for parallel
  requests are unchanged.

Shares apply across distinct keys. A key carrying a large fraction of traffic,
such as a session identifier shared by many clients, sends all of that traffic
to one revision. Leave affinity off when a few keys dominate traffic.

### Sticky Assignment

Rendezvous moves a key whenever shares change.
During a surge, a session that started on the old revision can move to the new
one on its next turn and lose its KV cache.
`affinity.sticky` keeps each keyed session on the revision it was first
assigned while that revision stays covered:

```yaml
      affinity:
        mode: prefix
        sticky:
          idleTTL: 30m       # optional
          maxSessions: 16384 # optional, per EPP replica
          timeout: 50ms      # optional
```

- A new session gets the rendezvous pick over the covered revisions, so new
  sessions still follow the shares.
  A live session keeps its revision through any later share change.
- Steady state assigns sessions too, so sessions that start before a second
  revision turns Ready keep the first one.
- When the assigned revision loses coverage, the session is re-picked once,
  and it stays on the new pick after the old revision is covered again.
- A new session whose request matches a `trafficSplit` route is assigned among
  the revisions of that route's class, and any other new session among the
  revisions default traffic reaches.
  While that class has no covered revision, default traffic serves the
  request and the session is not assigned.
  An assignment is kept while its revision is covered and either default
  traffic or some route reaches it.
- A request whose endpoints or `trafficSplit` route lack the assigned
  revision, an overflowed request, and a request with a strict revision header
  are served without changing the assignment.
  A session that keeps sending requests its assigned class does not serve,
  because it starts or stops matching a route for good, is therefore served by
  rendezvous until its assignment ends.
  Coordination for parallel requests still outranks the assignment.
- An assignment ends `idleTTL` after the last request of its session on any
  replica.
  A replica replaces it only after a further margin of twice the sum of the
  table's 1s refresh interval and `timeout` (2.1s by default), the time a
  request on another replica takes to reach it.
  A request that reaches it later can still be overridden: one whose
  publication keeps failing, or one whose refreshes start late on both
  replicas because each publish waits for the next 250ms tick, up to 0.5s past
  the margin.
- Replicas whose Pod watches see a rollout change at different times can
  disagree on which revisions are covered.
  Each can then re-pick a session the other assigned, so a session can move
  more than once until their views agree.

#### Storage Contract

Without a CrossReplicaSyncer, each EPP replica keeps its own table.
With one, replicas share it as follows:

1. **State key.** `disaggregatedset-rollout-sticky:<plugin name>:<hash>`,
   where the hash covers `scope.labelSelector`, `revisionLabelKey`, and
   `roleLabelKey`.
   Deployments sharing a store need different plugin names or selectors.
2. **Values.** Each replica publishes its table as 64 fixed shard IDs (`00`
   to `3f`; a key lives in shard `key mod 64`).
   Keep a `p2p-syncer`'s `maxEntriesPerKey` (default `16384`) at `64` or more:
   below that, a replica never holds every peer shard at once.
   Every replica publishes every ID, so the p2p syncer, which accepts only IDs
   a replica sends itself, receives every peer shard.
3. **Publishing.** A replica sends the shards holding a new session or a re-pick
   right away, at most once every 50ms, and once a second it sends every
   shard.
   It also runs every 250ms, to retry a failed send and to adopt peer entries.
   A request on a known session changes only its last use and waits for the
   once-a-second refresh.
   The refresh keeps unchanged shards alive at peers under the syncers'
   default `stateTTL` of 2s, and reaches peers that joined after a change was
   sent.
   The table asks for a state TTL of three refreshes, 3s.
   `redis-syncer` and `p2p-syncer` keep a shard for the longer of that and
   their own `stateTTL`.
   That TTL expires a stopped replica's shards.
   A shard whose send fails is sent again on the next tick.
   A replica's publishes run one at a time, so a slow send never overwrites a
   later send of the same shard.
4. **Entry.** Revision, generation, assignment time, a random 64-bit ID of
   the assigning replica, and last use.
5. **Merge.** Copies idle past `idleTTL` plus the replacement margin above
   are dropped first, so an expired assignment never wins over a newer one,
   and a publish does not drop an assignment a decision would still keep.
   Of the rest, the higher generation wins, then the earlier assignment, then
   the smaller replica and revision names; last use is the latest of all
   copies.
   The merge is order-independent, so replicas converge on the same entry
   without a linearizable store.
   Within one replica, decisions on a key are serialized, and every request
   gets the revision the table stores.
6. **Adoption.** Each publish copies live peer entries into the local table,
   so assignments outlive the replica that made them.
   Adoption does not count as a use, so publishing never keeps an idle
   session alive.
   Adoption of a shard waits for the decisions on that shard, so a request
   never gets a revision that a peer entry replaced while it was decided.
   Local entries idle past `idleTTL` plus the replacement margin are dropped
   before peer entries are admitted, peer entries are admitted up to the same
   age, and when new peer entries do not all fit, the most recently used are
   kept.
   A full shard frees the slots of entries idle past `idleTTL` alone.
7. **Startup.** Publishing starts on the first readiness check or sticky
   request, after the config loader has set the syncer, and keeps that
   syncer.
   The table has loaded the peers' assignments once two refreshes of every
   shard have succeeded one second apart and a later publish read a snapshot
   from at least one peer for every shard: `redis-syncer` returns peer shards
   with each write, and a `p2p-syncer` peer sends this replica its shards when
   it connects, and on its first refresh after this replica's first one, since
   shards that arrive before that are dropped.
   A successful send alone does not load the table, since a `p2p-syncer` send
   that reaches no peer succeeds too.
   One peer is enough, and it may be one that is still loading.
   With `p2p-syncer`, which delivers each peer's shards separately, replicas
   that join at the same time can therefore report ready before an older
   replica's shards arrive, and can move its sessions until they do.
   Until the table loads, a session with a covered assignment already
   received keeps it, and the request counts as a use, stored locally, so a
   session in use does not expire while the table loads.
   Any other session is served by rendezvous, not stored, and counted as
   `not_loaded`, so a later request gets a peer's assignment instead of a
   competing one.
   A load still running 1s after publishing starts is logged once at the
   default verbosity, the level the table logs slow operations at.
   A replica cannot tell that no peer exists from a peer it has not reached
   yet, because neither syncer reports its peer count.
   So 10s after publishing starts, the Screener reports ready and stores new
   sessions even if the table has not loaded.
   A single replica therefore stores sessions from 10s after it starts, and an
   unreachable store does not keep the EPP out of service.
   A load that ends that way is logged at the default verbosity.
   A `p2p-syncer` replica gets shards only from peers that have discovered it,
   and `k8s-peer-discovery` lists only Ready Pods unless `includeNotReady` is
   set.
   Set it on every replica, as the chart does for `p2p`.
   Without it a joining replica always waits the 10s, then takes traffic
   before it has the peers' assignments, and can move live sessions until they
   arrive, about a second later.
8. **First assignment.** When the syncer shares state with peers and supports
   `GetOrSet` (`redis-syncer`), a new session's first pick is stored under
   `<state key>:first` with `coordinationTTL`, so concurrent first requests on
   different replicas agree.
   `local-syncer` is not used for it, since it shares nothing and never
   expires a key.
   A new session whose shard is full is rejected before the call and leaves
   no entry behind.
   When concurrent first requests race for a shard's last slot, the one that
   finds the shard full after the call may already have created an entry.
   That entry expires `coordinationTTL` after it was created (180s by
   default), never changes another session's assignment, and the request is
   served by rendezvous and counted as full.
   Concurrent requests for the same session may all reach the call, which
   arbitrates between them.
   An assignment the call returns is public, whichever replica made it, so a
   request ranks it by the merge order above with the assignments in its
   table and in the peer shards it holds, and uses the highest live one.
   An assignment idle past `idleTTL` plus the replacement margin above, or no
   longer covered, is not reused.
   Its replacement goes through `GetOrSet` too, under a name derived from the
   rejected assignment, so replicas that reject the same assignment agree on
   one replacement, which can itself be replaced the same way.
   The ranking is repeated before each call, so nothing is replaced once a
   usable assignment has arrived.
   The calls of one request share `timeout`.
   When a call fails or `timeout` is spent, the request uses an assignment
   that has arrived meanwhile, unless one it rejected outranks it, and
   otherwise stores its local pick.
   Whether Redis kept the pick is unknown then, so the pick keeps the
   assignment time it was sent with, and its generation stays above every
   assignment the request rejected.
   So with a healthy store, and as long as a revision that lost coverage does
   not come back, replicas that see the same coverage serve one revision.
   That needs a `coordinationTTL` longer than the tables take to be exchanged,
   about a second: once the coordination entry has expired, only the table
   carries an assignment to another replica.
   After a failed call, or when a revision is covered again within
   milliseconds of its loss, they can serve different ones until the next
   exchange of tables, and the session then moves once on one of them.
   With `p2p-syncer`, conflicting first picks converge on the earliest within
   about 50ms plus delivery, and a turn in that window can land on the other
   revision.
9. **Re-pick.** A re-pick after coverage loss is one generation above the
   entry it replaces, so a delayed copy of the old assignment cannot win.
   With `redis-syncer` it goes through `GetOrSet` under a name derived from
   the assignment it replaces, so replicas that re-pick the same assignment
   agree on one revision.
   The re-pick stands even if the old revision is covered again before the
   call returns.
   `redis-syncer` reads peer shards only when it writes them, so another
   replica's re-pick reaches a replica by its next refresh, within about a
   second.
10. **Bounds.** `maxSessions` is split over the 64 shards, the remainder one
    each to the first shards, so neither assignment nor adoption holds more
    than `maxSessions` entries.
    Below 64, some shards hold none, and their sessions are served by
    rendezvous.
    A new session in a full shard, after its idle entries are swept, is served
    by rendezvous and not stored.
    A session whose assignment a peer holds, when it is used or picked again
    on a full shard, takes the slot of the shard's least recently used entry
    if that entry was used before it, so a session in use there does not
    expire and a re-pick there does not revert.
    An entry used no earlier than it is never evicted, and a new session never
    evicts.
    An evicted entry lives on at peers that adopted it, and its next request
    here reuses their copy; with no copy left, it is a new session.
    An entry encodes to at most 72 bytes with a 20-character revision and 115
    bytes with a 63-character one.
    A full publish at the maximum `maxSessions` of 32768, with every entry at
    its largest encoding, is at most 3,775,360 bytes, under half of
    `p2p.MaxQueuedBytes`, the p2p syncer's 8 MiB queue per peer.
    That bound counts encoded shard payloads, not the envelopes the queue
    charges, and other plugins share the queue.
    A send the queue drops is not reported to the table, so it is not resent
    before the next refresh.
    Bounding the full wire size and reporting drops is left to a follow-up.
11. **Cost.** `BenchmarkPublishBytesPerPeer` in `stickytable` publishes for
    60 simulated seconds while each session sends a request every 10s and
    0.1% of sessions per second are new.
    It measured these bytes per second sent to each peer with `p2p-syncer`,
    or to Redis with `redis-syncer`, which also returns every peer's copy:
    80,010 at 1,000 live sessions, 701,369 at 10,000, and 7,003,229 at 65,536
    (above the `maxSessions` limit, for scale).
    Most of it is the once-a-second refresh.
    The benchmark publishes every 250ms, while the Screener sends a new
    session's shard within 50ms, so a new session adds at most one shard send
    to each peer.
    When new sessions touch every shard all the time, every shard is sent
    every 50ms, twenty times the refresh.
    Size `maxSessions` to the sessions live during a rollout, not to all
    traffic, from the `revision_sticky_sessions` gauge under
    [Metrics](#metrics).

### Prefix Cache Affinity

Requests with nothing to key on, such as pre-tokenized, multimodal, stateful
Responses, and completions requests, otherwise fall back to the weighted random
draw. `affinity.prefixCache` sends them to the revision whose endpoints hold the
longest cached prefix of the request, as reported by `PrefixCacheMatchInfo`:

```yaml
    revisionGating:
      mode: max-role
      requiredRoles: [prefill, decode]
      affinity:
        mode: prefix
        sources:
        - header: x-session-id
        prefixCache:
          producerName: ""            # default PrefixCacheMatchInfo producer
          minLeadBlocks: 2
          shareSlack: 0.1
```

- The Screener requires `PrefixCacheMatchInfo`, so the prefix cache producer
  and the tokenizer it consumes run during request handling, before the
  Screener, and are created when not configured; see
  [Producer Setup](#producer-setup).
- The selection order is a strict revision header, a coordinated decision, a
  session identifier from `sources`, the text conversation prefix, the prefix
  cache, then the weighted random draw. Requests keyed today keep rendezvous
  selection and its properties.
- For each covered revision, the cache step takes the most matched blocks on
  any of its in-scope endpoints, of any role. A revision whose endpoints carry
  no match info counts as zero. The top revision is chosen when it leads every
  other covered revision by at least `minLeadBlocks`; otherwise the request
  falls back to the weighted random draw.
- **Share budget.** The Screener keeps a moving average, over roughly its last
  100 selections, of the fraction of requests it sent to each revision. Strict
  header requests are not counted. The cache step may choose a revision only
  while that fraction is at most its share plus `shareSlack`. Without the
  budget, a prompt shared by many sessions and cached only on the old revision
  would send every new session there, and the new revision would never cache
  it.
- A full cache pick overflows to a weighted random pick among revisions with
  room, and the cache pick is the candidate stored for parallel requests under
  the decision ID.
- Each EPP replica reads its own prefix cache index, so replicas can choose
  different revisions for the same request.

#### Producer Setup

The match info must cover the endpoints of every revision, so the prefix cache
producer runs during request handling, on the located endpoints before
screeners, rather than after screening as it does by default. See
[Request Control](../../../../../../../docs/architecture.md#request-control)
for the phases.

**Minimal.** Configure only the Screener with `prefixCache: {}`. At startup the
EPP creates an `approx-prefix-cache-producer` and a `token-producer` with the
tokenizer-free `estimate` backend, and runs both during request handling.

**Explicit producers.** Configure the producers to set their parameters, for
example to tokenize with the vLLM render backend, or to share one prefix index
with `prefix-cache-scorer` (abbreviated):

```yaml
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: token-producer
  parameters:
    modelName: "${MODEL_NAME}"
    vllm:
      url: "http://vllm-render.default.svc.cluster.local:8000"
- type: approx-prefix-cache-producer
  name: prefix-producer
- type: disaggregatedset-rollout-screener
  name: rollout-screener
  parameters:
    scope:
      labelSelector: "disaggregatedset.x-k8s.io/name=my-set"
    revisionGating:
      mode: max-role
      requiredRoles: [prefill, decode]
      affinity:
        mode: prefix
        prefixCache:
          producerName: prefix-producer
- type: prefix-cache-scorer
  parameters:
    prefixMatchInfoProducerName: prefix-producer
- type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: prefix-cache-scorer
    weight: 1
  - pluginRef: max-score-picker
```

- `prefix-producer` runs during request handling because the Screener consumes
  its data, and `token-producer` follows because `prefix-producer` consumes
  its tokens. A `requestHandler.dataProducers` entry is not needed; listing
  either producer there has the same effect.
- A producer runs once per request. `prefix-cache-scorer` reads the match info
  that `prefix-producer` wrote during request handling, on the endpoints that
  survive screening.
- `producerName` and `prefixMatchInfoProducerName` must name the producer when
  it has a `name`. Leave them empty for an unnamed `approx-prefix-cache-producer`
  or the auto-created one.
- Pre-tokenized requests carry their token IDs, which the prefix producer
  hashes; see the [token producer](../../dataproducer/tokenizer/README.md)
  for which requests still need rendering.
- Producers that run during request handling match every located endpoint,
  about twice the per-endpoint lookups during a two-revision rollout, and run
  even for requests the screeners reject.

**Verify the wiring.**

- At startup, the EPP logs `DataProducer runs before screeners` with
  `phase=RequestHandling` for each such producer, here `prefix-producer` and
  `token-producer`.
- Startup fails when `producerName` names no configured producer: `no default
  producer found for missing data key PrefixCacheMatchInfoDataKey/<name>`.
- `llm_d_epp_plugin_duration_seconds{extension_point="RequestHandlingDataProducer"}`
  records the latency of producers that run during request handling.
- A rising `outcome="missing_match_info"` on
  `llm_d_epp_disaggregatedset_revision_cache_affinity_total`
  means match info does not reach the Screener, for example because the
  producer fails or times out.

## DisaggregatedSet Slice Affinity

A `DisaggregatedSet` slice groups cooperating role replicas through the
`disaggregatedset.x-k8s.io/slice` label. A slice can represent endpoints placed
within one NVL72 NVLink domain. Preferring the same slice can avoid a slower
cross-domain KV-cache transfer while retaining fallback capacity when that
slice is unavailable or overloaded.

Strict revision selection is supported in P/D by forwarding
`x-llm-d-disagg-revision`. E/P/D uses the shared decision ID only for parallel
requests that start before that header exists. Slice selection is a soft
preference, so KV-cache and load-aware scoring can select another slice when it
is a better candidate. The affinity scorer returns the actually selected slice
to the coordinator by default.

The scorer weight represents how preferable the same NVL72 domain is relative
to the other scorers in the profile. Benchmark same-slice and cross-slice KV
transfers with representative traffic. Choose a weight that normally avoids a
cross-domain transfer but still lets health and load scorers select another
endpoint when the same-slice endpoint is overloaded.

A matching endpoint receives the full configured weight and a non-matching
endpoint receives zero. For example, assume a load scorer has weight `5`. If
the same-slice endpoint receives a load score of `0.4` and the cross-slice
endpoint receives `0.9`, their weighted load scores are `2.0` and `4.5`. The
cross-slice endpoint has a `2.5` advantage, so the slice weight must be greater
than `2.5` for the same-slice endpoint to win in that example. Production
values depend on the other configured scorers and their runtime scores.

## Fail-Closed Behavior

With `sum` or `max-role`, a revision is ineligible until every required role
has at least one Ready Pod. If no revision survives, request control returns
HTTP 503.

When revision gating is enabled, EPP does not report ready until the data layer
has processed every Pod notification from the initial Kubernetes list.
Kubernetes therefore does not send traffic during cache initialization. After
EPP is ready, a revision that loses a required role still returns HTTP 503 until
the role is Ready again.

A strict header with no matching endpoint also returns HTTP 503. The plugin
never silently substitutes another revision or crosses revisions.

## Metrics

- `llm_d_epp_disaggregatedset_strict_revision_no_match_total`: strict revision
  selections that matched no endpoint and failed closed.
- `llm_d_epp_disaggregatedset_revision_gating_share`: current weighted share
  from `0` to `1` for each observed revision. Incomplete revisions report `0`.
- `llm_d_epp_disaggregatedset_revision_selection_total`:
  requests screened onto a revision, labeled by `revision` and by `source`, the
  path that chose it: `header` (strict revision header), `coordinated`
  (revision already stored under the decision ID), `session` (affinity session
  identifier), `prefix` (affinity conversation prefix), `cache` (prefix cache
  affinity), `sticky` (the session's sticky assignment), `random` (affinity off or nothing to key on), or `single` (only
  one covered revision). Overflowed requests keep the source of their draw. A
  strict header that matches no endpoint is not counted here. The share of
  `session`, `prefix`, and `cache` shows how much traffic revision affinity
  covers. Set log verbosity to `4` to log the request ID, revision, and source
  of every selection.

- `llm_d_epp_disaggregatedset_revision_cache_affinity_total`:
  prefix cache lookups for requests with no affinity key, labeled by `outcome`:
  `chosen`, `no_lead` (no revision led by `minLeadBlocks`), `over_budget` (the
  leading revision ran above its share plus `shareSlack`), or
  `missing_match_info` (no covered endpoint carried match info). Log verbosity
  `4` also logs the matched blocks per revision of every lookup.

- `llm_d_epp_disaggregatedset_revision_sticky_total`: sticky assignment
  events that are not selections, labeled by `outcome`: `full` (a new session
  not stored because its shard is full), `coordination_error` (a first
  assignment whose `GetOrSet` failed or timed out), `publish_error` (a
  publish of the table that failed), or `not_loaded` (a session served by
  rendezvous, and not stored, before the table loaded the peers'
  assignments).

- `llm_d_epp_disaggregatedset_revision_sticky_sessions`: sessions used within
  `idleTTL` whose sticky assignment this replica holds, recorded once a
  second.
  It includes the sessions adopted from peers, so with a CrossReplicaSyncer
  every replica reports about the same sessions: compare the maximum over
  replicas, not their sum, with `maxSessions`.
  Sessions are spread over 64 shards by hash, and the first shard fills before
  the table does, so `full` can be counted while this gauge is still below
  `maxSessions`.

The share gauge, the overflow counter, and the selection counter remove a
revision's series when that revision disappears from the observed Pod set.
